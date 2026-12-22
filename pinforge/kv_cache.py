"""Drop-in HuggingFace transformers.Cache subclass powered by PinForge-QuasiQuant.

Usage:
    from pinforge.kv_cache import PinForgeKVCache

    cache = PinForgeKVCache(bits=2)
    out = model.generate(input_ids, max_new_tokens=64, past_key_values=cache)
    print(cache.memory_breakdown())

Design:
- Zero uncompressed prefix copies retained inside the cache object.
- Initial prefill tokens are immediately compressed on-device (MPS/CUDA/CPU)
  into true uint8 bit-packed codes (4 x 2-bit or 2 x 4-bit per byte) plus FP16
  per-token MMSE scales and FP16 per-channel Key anchor mean mu_K.
- Newly decoded tokens append into a small bounded FP16 residual tail buffer
  (default 32 tokens) and flush-pack into the uint8 prefix whenever full,
  reusing the anchor mu_K for zero extra DC header growth.
- Exact live tensor byte accounting via .numel() * .element_size() across all
  layers (packed codes + scales + mu_K + live FP16 tail).
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from pinforge.kernels.quasiquant_torch import (
    PackedQuasiQuantTensor,
    quasiquant_decode,
    quasiquant_encode,
)
from pinforge.kernels.triton_quasiquant import (
    TRITON_AVAILABLE,
    quasiquant_decode_triton,
    quasiquant_encode_triton,
)


class PinForgeKVCacheLayer(CacheLayerMixin):
    """Single-layer bit-packed PinForge-QuasiQuant KV cache compatible with Transformers 4.x & 5.x."""

    is_sliding = False
    is_croppable = True
    is_compileable = False
    supports_early_init = False

    def __init__(
        self,
        *,
        layer_idx: int,
        bits: int = 2,
        rounds: int = 2,
        seed: int = 20261222,
        residual_window: int = 32,
        transform: str = "auto",
        use_triton: bool = True,
        beta: float = 1.0,
    ) -> None:
        super().__init__()
        if bits not in (1, 2, 4):
            raise ValueError(f"Unsupported bits={bits}; expected 1, 2, or 4")
        if residual_window < 0:
            raise ValueError("residual_window must be >= 0")
        self.layer_idx = int(layer_idx)
        self.bits = int(bits)
        self.rounds = int(rounds)
        self.seed = int(seed)
        self.residual_window = int(residual_window)
        self.transform = transform
        self.use_triton = bool(use_triton)
        self.beta = float(beta)

        self.seed_k = self.seed + self.layer_idx * 31
        self.seed_v = self.seed + self.layer_idx * 31 + 1009

        # Only packed uint8 payloads (+ FP16 scales/mu_K) and bounded FP16 tail live here.
        self.packed_k: PackedQuasiQuantTensor | None = None
        self.packed_v: PackedQuasiQuantTensor | None = None
        self.tail_k: torch.Tensor | None = None
        self.tail_v: torch.Tensor | None = None
        self.dtype: torch.dtype | None = None
        self.device: torch.device | None = None
        self._head_dim: int = 0
        self._kv_heads: int = 0
        self._batch_size: int = 0
        self._total_seq_len: int = 0

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor | None = None
    ) -> None:
        del value_states
        self.dtype = key_states.dtype
        self.device = key_states.device
        self._batch_size = int(key_states.shape[0])
        self._kv_heads = int(key_states.shape[1])
        self._head_dim = int(key_states.shape[-1])
        self.is_initialized = True

    def _encode_k(self, k: torch.Tensor, *, anchor_mean: torch.Tensor | None) -> PackedQuasiQuantTensor:
        if self.use_triton and TRITON_AVAILABLE and k.is_cuda and self.bits in (2, 4):
            return quasiquant_encode_triton(
                k,
                bits=self.bits,
                rounds=self.rounds,
                seed=self.seed_k,
                center_channels=(anchor_mean is None),
                anchor_mean=anchor_mean,
                beta=self.beta,
            )
        return quasiquant_encode(
            k,
            bits=self.bits,
            rounds=self.rounds,
            seed=self.seed_k,
            center_channels=(anchor_mean is None),
            anchor_mean=anchor_mean,
            beta=self.beta,
            transform=self.transform,
        )

    def _encode_v(self, v: torch.Tensor) -> PackedQuasiQuantTensor:
        if self.use_triton and TRITON_AVAILABLE and v.is_cuda and self.bits in (2, 4):
            return quasiquant_encode_triton(
                v,
                bits=self.bits,
                rounds=self.rounds,
                seed=self.seed_v,
                center_channels=False,
                beta=self.beta,
            )
        return quasiquant_encode(
            v,
            bits=self.bits,
            rounds=self.rounds,
            seed=self.seed_v,
            center_channels=False,
            beta=self.beta,
            transform=self.transform,
        )

    def _decode(self, pq: PackedQuasiQuantTensor, out_dtype: torch.dtype) -> torch.Tensor:
        if self.use_triton and TRITON_AVAILABLE and pq.device.type == "cuda" and pq.bits in (2, 4):
            return quasiquant_decode_triton(pq, out_dtype=out_dtype)
        return quasiquant_decode(pq, out_dtype=out_dtype, transform=self.transform)

    def _pack_into_prefix(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        anchor = self.packed_k.channel_mean if self.packed_k is not None else None
        pk_new = self._encode_k(k_chunk, anchor_mean=anchor)
        pv_new = self._encode_v(v_chunk)
        if self.packed_k is None or self.packed_v is None:
            self.packed_k = pk_new
            self.packed_v = pv_new
        else:
            self.packed_k.append_inplace(pk_new)
            self.packed_v.append_inplace(pv_new)

    def _materialize_kv(self, out_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if self.packed_k is not None and self.packed_v is not None:
            k_pre = self._decode(self.packed_k, out_dtype)
            v_pre = self._decode(self.packed_v, out_dtype)
            if self.tail_k is not None and self.tail_v is not None:
                return (
                    torch.cat((k_pre, self.tail_k.to(out_dtype)), dim=-2),
                    torch.cat((v_pre, self.tail_v.to(out_dtype)), dim=-2),
                )
            return k_pre, v_pre
        assert self.tail_k is not None and self.tail_v is not None
        return self.tail_k.to(out_dtype), self.tail_v.to(out_dtype)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        *args: Any,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress incoming KV states into packed uint8 storage and return full attention KV.

        Wait-free contract: returns transient FP16/BF16 KV tensors for the current
        layer's attention op without retaining uncompressed prefix copies.
        """
        del cache_kwargs, args, extra_kwargs
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        new_len = int(key_states.shape[-2])
        self._total_seq_len += new_len

        # Initial prefill (or large chunk append): compress immediately when >= 16 tokens
        # (or whenever residual_window == 0).
        if self.packed_k is None and (self.residual_window == 0 or new_len >= 16):
            if self.tail_k is not None and self.tail_v is not None:
                k_in = torch.cat((self.tail_k, key_states), dim=-2)
                v_in = torch.cat((self.tail_v, value_states), dim=-2)
                self.tail_k = None
                self.tail_v = None
            else:
                k_in = key_states
                v_in = value_states
            self._pack_into_prefix(k_in, v_in)
            return self._materialize_kv(key_states.dtype)

        # Streaming append into bounded FP16 tail buffer.
        if self.tail_k is None or self.tail_v is None:
            self.tail_k = key_states
            self.tail_v = value_states
        else:
            self.tail_k = torch.cat((self.tail_k, key_states), dim=-2)
            self.tail_v = torch.cat((self.tail_v, value_states), dim=-2)

        tail_len = int(self.tail_k.shape[-2])
        if self.residual_window == 0:
            self._pack_into_prefix(self.tail_k, self.tail_v)
            self.tail_k = None
            self.tail_v = None
        elif tail_len >= self.residual_window:
            self._pack_into_prefix(self.tail_k, self.tail_v)
            self.tail_k = None
            self.tail_v = None

        return self._materialize_kv(key_states.dtype)

    def get_seq_length(self) -> int:
        if not self.is_initialized:
            return 0
        return self._total_seq_len

    def get_max_cache_shape(self) -> int:
        return -1

    def get_max_length(self) -> int:
        return -1

    def get_mask_sizes(
        self,
        cache_position: torch.Tensor | int | None = None,
        *,
        query_length: int | None = None,
    ) -> tuple[int, int]:
        kv_offset = 0
        if query_length is not None:
            q_len = int(query_length)
        elif isinstance(cache_position, int):
            q_len = int(cache_position)
        elif cache_position is not None:
            q_len = int(cache_position.shape[0])
        else:
            q_len = 0
        return self.get_seq_length() + q_len, kv_offset

    def crop(self, max_length: int) -> None:
        if max_length < 0:
            max_length = self._total_seq_len - abs(max_length)
        if max_length >= self._total_seq_len:
            return
        max_length = max(0, max_length)
        pre_len = self.packed_k.seq_len if self.packed_k is not None else 0
        if max_length <= pre_len:
            if self.packed_k is not None and self.packed_v is not None:
                if max_length == 0:
                    self.packed_k = None
                    self.packed_v = None
                else:
                    self.packed_k.crop(max_length)
                    self.packed_v.crop(max_length)
            self.tail_k = None
            self.tail_v = None
        else:
            keep_tail = max_length - pre_len
            if self.tail_k is not None and self.tail_v is not None:
                self.tail_k = self.tail_k[..., :keep_tail, :].contiguous()
                self.tail_v = self.tail_v[..., :keep_tail, :].contiguous()
        self._total_seq_len = max_length

    def batch_repeat_interleave(self, repeats: int) -> None:
        if self._total_seq_len == 0:
            return
        if self.packed_k is not None and self.packed_v is not None:
            self.packed_k.batch_repeat_interleave(repeats)
            self.packed_v.batch_repeat_interleave(repeats)
        if self.tail_k is not None and self.tail_v is not None:
            self.tail_k = self.tail_k.repeat_interleave(repeats, dim=0)
            self.tail_v = self.tail_v.repeat_interleave(repeats, dim=0)
        self._batch_size *= repeats

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        if self._total_seq_len == 0:
            return
        if self.packed_k is not None and self.packed_v is not None:
            self.packed_k.batch_select_indices(indices)
            self.packed_v.batch_select_indices(indices)
        if self.tail_k is not None and self.tail_v is not None:
            idx_t = indices.to(self.tail_k.device)
            self.tail_k = self.tail_k.index_select(0, idx_t)
            self.tail_v = self.tail_v.index_select(0, idx_t)
        self._batch_size = int(indices.shape[0])

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.batch_select_indices(beam_idx)

    def reset(self) -> None:
        self.packed_k = None
        self.packed_v = None
        self.tail_k = None
        self.tail_v = None
        self._total_seq_len = 0

    def offload(self) -> None:
        if self.packed_k is not None and self.packed_v is not None:
            self.packed_k = self.packed_k.to("cpu")
            self.packed_v = self.packed_v.to("cpu")
        if self.tail_k is not None and self.tail_v is not None:
            self.tail_k = self.tail_k.to("cpu", non_blocking=True)
            self.tail_v = self.tail_v.to("cpu", non_blocking=True)

    def prefetch(self) -> None:
        if self.device is None:
            return
        if self.packed_k is not None and self.packed_v is not None and self.packed_k.device != self.device:
            self.packed_k = self.packed_k.to(self.device)
            self.packed_v = self.packed_v.to(self.device)
        if self.tail_k is not None and self.tail_v is not None and self.tail_k.device != self.device:
            self.tail_k = self.tail_k.to(self.device, non_blocking=True)
            self.tail_v = self.tail_v.to(self.device, non_blocking=True)

    def memory_breakdown(self) -> dict[str, int]:
        """Exact allocated tensor bytes for this layer (zero hidden buffers)."""
        kb = (
            self.packed_k.nbytes_breakdown()
            if self.packed_k is not None
            else {"packed_bytes": 0, "scale_bytes": 0, "channel_mean_bytes": 0, "total_bytes": 0}
        )
        vb = (
            self.packed_v.nbytes_breakdown()
            if self.packed_v is not None
            else {"packed_bytes": 0, "scale_bytes": 0, "channel_mean_bytes": 0, "total_bytes": 0}
        )
        tail_bytes = 0
        if self.tail_k is not None:
            tail_bytes += int(self.tail_k.numel() * self.tail_k.element_size())
        if self.tail_v is not None:
            tail_bytes += int(self.tail_v.numel() * self.tail_v.element_size())
        fp16_equiv = 2 * self._batch_size * self._kv_heads * self._total_seq_len * self._head_dim * 2
        return {
            "packed_k_bytes": kb["packed_bytes"],
            "scale_k_bytes": kb["scale_bytes"],
            "mu_k_bytes": kb["channel_mean_bytes"],
            "packed_v_bytes": vb["packed_bytes"],
            "scale_v_bytes": vb["scale_bytes"],
            "tail_fp16_bytes": tail_bytes,
            "total_bytes": kb["total_bytes"] + vb["total_bytes"] + tail_bytes,
            "fp16_equiv_bytes": fp16_equiv,
            "packed_tokens": self.packed_k.seq_len if self.packed_k is not None else 0,
            "tail_tokens": int(self.tail_k.shape[-2]) if self.tail_k is not None else 0,
            "total_tokens": self._total_seq_len,
        }


class PinForgeKVCache(Cache):
    """Drop-in HuggingFace transformers.Cache storing real uint8-packed QuasiQuant KV tensors."""

    def __init__(
        self,
        bits: int = 2,
        *,
        rounds: int = 2,
        seed: int = 20261222,
        residual_window: int = 32,
        transform: str = "auto",
        use_triton: bool = True,
        beta: float = 1.0,
        num_layers: int | None = None,
    ) -> None:
        if bits not in (1, 2, 4):
            raise ValueError(f"Unsupported bits={bits}; expected 1, 2, or 4")
        self.bits = int(bits)
        self.rounds = int(rounds)
        self.seed = int(seed)
        self.residual_window = int(residual_window)
        self.transform = transform
        self.use_triton = bool(use_triton)
        self.beta = float(beta)

        if num_layers is not None:
            layers = [self._make_layer(i) for i in range(num_layers)]
            super().__init__(layers=layers)
        else:
            # Lazily append per-layer PinForgeKVCacheLayer on first update() call.
            super().__init__(layers=[])

    def _make_layer(self, layer_idx: int) -> PinForgeKVCacheLayer:
        return PinForgeKVCacheLayer(
            layer_idx=layer_idx,
            bits=self.bits,
            rounds=self.rounds,
            seed=self.seed,
            residual_window=self.residual_window,
            transform=self.transform,
            use_triton=self.use_triton,
            beta=self.beta,
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        *args: Any,
        **extra_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        while len(self.layers) <= layer_idx:
            self.layers.append(self._make_layer(len(self.layers)))
        return self.layers[layer_idx].update(
            key_states, value_states, cache_kwargs, *args, **extra_kwargs
        )

    def get_max_length(self, layer_idx: int | None = None) -> int:
        if not self.layers:
            return -1
        if layer_idx is not None and layer_idx >= len(self.layers):
            return -1
        return -1

    def flush_all(self) -> None:
        """Force-compress any pending FP16 tail tokens across all layers."""
        for layer in self.layers:
            if (
                isinstance(layer, PinForgeKVCacheLayer)
                and layer.tail_k is not None
                and layer.tail_v is not None
            ):
                layer._pack_into_prefix(layer.tail_k, layer.tail_v)
                layer.tail_k = None
                layer.tail_v = None

    def memory_breakdown(self) -> dict[str, Any]:
        """Aggregate exact allocated tensor bytes across all active layers."""
        totals = {
            "packed_k_bytes": 0,
            "scale_k_bytes": 0,
            "mu_k_bytes": 0,
            "packed_v_bytes": 0,
            "scale_v_bytes": 0,
            "tail_fp16_bytes": 0,
            "total_bytes": 0,
            "fp16_equiv_bytes": 0,
        }
        packed_tokens = 0
        tail_tokens = 0
        total_tokens = 0
        for layer in self.layers:
            if not isinstance(layer, PinForgeKVCacheLayer):
                continue
            b = layer.memory_breakdown()
            for k in totals:
                totals[k] += b[k]
            packed_tokens = b["packed_tokens"]
            tail_tokens = b["tail_tokens"]
            total_tokens = b["total_tokens"]
        fp16_b = totals["fp16_equiv_bytes"]
        tot_b = totals["total_bytes"]
        eff_bpd = (tot_b * 8.0) / (fp16_b / 2.0) if fp16_b > 0 else 0.0
        ratio = (fp16_b / float(tot_b)) if tot_b > 0 else 0.0
        return {
            **totals,
            "num_layers": len(self.layers),
            "packed_tokens": packed_tokens,
            "tail_tokens": tail_tokens,
            "total_tokens": total_tokens,
            "total_mb": round(tot_b / (1024.0 * 1024.0), 4),
            "fp16_equiv_mb": round(fp16_b / (1024.0 * 1024.0), 4),
            "effective_bpd": round(eff_bpd, 4),
            "compression_ratio_vs_fp16": round(ratio, 4),
        }

    def memory_bytes(self) -> int:
        """Exact total bytes held by all live tensors inside this cache."""
        return int(self.memory_breakdown()["total_bytes"])

    def effective_bpd(self) -> float:
        """Exact effective bits per KV element including scales, mu_K, and live tail."""
        return float(self.memory_breakdown()["effective_bpd"])

    def compression_ratio_vs_fp16(self) -> float:
        """Exact compression ratio relative to an uncompressed FP16 DynamicCache."""
        return float(self.memory_breakdown()["compression_ratio_vs_fp16"])


__all__ = ["PinForgeKVCache", "PinForgeKVCacheLayer"]
