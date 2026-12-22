"""GPU-native KV-cache quantization kernels for PinForge-QuasiQuant."""

from pinforge.kernels.quasiquant_torch import (
    PackedQuasiQuantTensor,
    TorchFWHTPlan,
    get_lloyd_max_torch,
    get_torch_fwht_plan,
    pack_nbits_torch,
    quasiquant_decode,
    quasiquant_encode,
    quasiquant_roundtrip_kv,
    unpack_nbits_torch,
)
from pinforge.kernels.triton_quasiquant import (
    TRITON_AVAILABLE,
    quasiquant_decode_triton,
    quasiquant_encode_triton,
    verify_triton_parity,
)

__all__ = [
    "TRITON_AVAILABLE",
    "PackedQuasiQuantTensor",
    "TorchFWHTPlan",
    "get_lloyd_max_torch",
    "get_torch_fwht_plan",
    "pack_nbits_torch",
    "quasiquant_decode",
    "quasiquant_decode_triton",
    "quasiquant_encode",
    "quasiquant_encode_triton",
    "quasiquant_roundtrip_kv",
    "unpack_nbits_torch",
    "verify_triton_parity",
]
