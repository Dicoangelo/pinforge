"""Universal PinForge autonomous R&D compiler.

Implements the four-stage inverted AION creative loop:
1. AutoGenesis: disjoint-silo outside-field mechanism seeding.
2. OrthoCascade: standardized feature projection, Marchenko-Pastur eRank tracking,
   and active rejection of near-duplicate tweaks (|r| > 0.92).
3. DeSitter-Search + PerelmanGate: metastable exploitation basin paired with a
   curvature-repelled exploration shell, strict feasibility gating, and exact
   2D Pareto frontier extraction.
4. HoloCode + Ed25519/Merkle: deduplicated zero-amnesia experiment ledger,
   single-shot evaluation on the unseen test split, and RFC 8032 + RFC 6962 sealing.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from pinforge.crypto import seal_ledger, sha256_canonical, verify_ledger, verify_ledger_report
from pinforge.exterior import mine_outside_mechanisms


def _to_json_native(value: Any) -> Any:
    """Convert numpy/scalar/container values into canonical JSON-compatible Python types."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float encountered in ledger serialization: {fval!r}")
        return fval
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_to_json_native(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _to_json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _normalize_param_value(val: Any) -> Any:
    native = _to_json_native(val)
    if isinstance(native, float):
        return round(native, 8)
    return native


@dataclass(frozen=True)
class CandidateSpec:
    """Immutable specification for a proposed algorithm or solver configuration."""

    candidate_id: str
    mechanism_family: str
    params: dict[str, Any]
    generation: int = 0
    parent_id: str | None = None
    inspiration_id: str | None = None
    origin: str = "seed"

    def canonical_hash(self) -> str:
        """Return deterministic SHA-256 hash of (mechanism_family, normalized params)."""
        norm_params = {k: _normalize_param_value(v) for k, v in sorted(self.params.items())}
        return sha256_canonical(
            {
                "mechanism_family": self.mechanism_family,
                "params": norm_params,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "mechanism_family": self.mechanism_family,
            "params": {k: _to_json_native(v) for k, v in sorted(self.params.items())},
            "generation": int(self.generation),
            "parent_id": self.parent_id,
            "inspiration_id": self.inspiration_id,
            "origin": self.origin,
            "canonical_hash": self.canonical_hash(),
        }


@dataclass
class EvalResult:
    """Evaluation outcome for a single candidate on a strict val or test split."""

    candidate_id: str
    split: str
    seed: int
    primary: float
    secondary: float
    feasible: bool = True
    constraint_violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    raw_outcomes: Any = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "split": self.split,
            "seed": int(self.seed),
            "primary": _to_json_native(self.primary),
            "secondary": _to_json_native(self.secondary),
            "feasible": bool(self.feasible),
            "constraint_violations": list(self.constraint_violations),
            "metrics": _to_json_native(self.metrics),
            "elapsed_ms": round(float(self.elapsed_ms), 4),
        }


class BenchmarkMission(ABC):
    """Protocol/base class defining a verifiable scientific or systems benchmark mission."""

    name: str
    domain: str
    description: str
    primary_metric: str
    higher_is_better: bool
    secondary_metric: str
    secondary_higher_is_better: bool = False
    inspiration_query: str = ""

    @abstractmethod
    def baseline_specs(self) -> list[CandidateSpec]:
        """Return reference baseline candidates to benchmark against."""

    @abstractmethod
    def search_space(self) -> dict[str, Any]:
        """Return mechanism families and bounded parameter specifications."""

    @abstractmethod
    def evaluate(self, candidate: CandidateSpec, split: str = "val", seed: int = 0) -> EvalResult:
        """Evaluate candidate strictly on split='val' or unseen split='test'."""

    @abstractmethod
    def pair_significance(self, winner_raw: Any, baseline_raw: Any) -> dict[str, Any]:
        """Compute exact paired statistical significance between winner and baseline."""


@dataclass
class ForgeReport:
    """Ed25519-sealed and Merkle-committed report emitted by PinForgeCompiler.forge()."""

    mission_name: str
    domain: str
    description: str
    primary_metric: str
    higher_is_better: bool
    secondary_metric: str
    secondary_higher_is_better: bool
    seed: int
    n_generations: int
    pop_size: int
    inspirations: list[dict[str, Any]]
    inspiration_meta: dict[str, Any]
    baselines_val: list[dict[str, Any]]
    winner_spec: dict[str, Any]
    winner_val: dict[str, Any]
    winner_test: dict[str, Any]
    baselines_test: list[dict[str, Any]]
    significance_vs_baselines: dict[str, dict[str, Any]]
    pareto_frontier: list[dict[str, Any]]
    generation_stats: list[dict[str, Any]]
    ledger_entries: list[dict[str, Any]]
    summary: dict[str, Any]
    merkle_root: str
    crypto_envelope: dict[str, Any]
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "pinforge-report-1.0",
            "mission_name": self.mission_name,
            "domain": self.domain,
            "description": self.description,
            "primary_metric": self.primary_metric,
            "higher_is_better": self.higher_is_better,
            "secondary_metric": self.secondary_metric,
            "secondary_higher_is_better": self.secondary_higher_is_better,
            "seed": int(self.seed),
            "n_generations": int(self.n_generations),
            "pop_size": int(self.pop_size),
            "inspirations": self.inspirations,
            "inspiration_meta": self.inspiration_meta,
            "baselines_val": self.baselines_val,
            "winner_spec": self.winner_spec,
            "winner_val": self.winner_val,
            "winner_test": self.winner_test,
            "baselines_test": self.baselines_test,
            "significance_vs_baselines": self.significance_vs_baselines,
            "pareto_frontier": self.pareto_frontier,
            "generation_stats": self.generation_stats,
            "ledger_entries": self.ledger_entries,
            "summary": self.summary,
            "merkle_root": self.merkle_root,
            "crypto_envelope": self.crypto_envelope,
            "elapsed_s": round(float(self.elapsed_s), 4),
        }

    def verify_report(self, *, expected_pub_b64: str | None = None) -> dict[str, Any]:
        """Return detailed SHA-256, RFC 6962 Merkle, and Ed25519 verification result."""
        return verify_ledger_report(self.to_dict(), expected_pub_b64=expected_pub_b64)

    def verify(self, *, expected_pub_b64: str | None = None) -> bool:
        """Return True iff the sealed report passes full cryptographic verification."""
        return verify_ledger(self.to_dict(), expected_pub_b64=expected_pub_b64)

    def save(self, path: str | Path) -> Path:
        """Write canonical JSON report to path and return the resolved Path."""
        out = Path(path).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return out


@dataclass(frozen=True)
class _ParamDef:
    name: str
    kind: str  # "float" | "int" | "bool" | "choice"
    low: float = 0.0
    high: float = 1.0
    log: bool = False
    choices: tuple[Any, ...] = ()


class _NormalizedSpace:
    """Normalized encoding and sampling wrapper for a mission search_space() dict."""

    def __init__(self, raw: Mapping[str, Any]) -> None:
        raw_fams = raw.get("mechanism_families") or raw.get("families") or ["default"]
        if not isinstance(raw_fams, Sequence) or isinstance(raw_fams, (str, bytes)):
            raise ValueError("search_space['mechanism_families'] must be a sequence of strings")
        self.families: list[str] = [str(f) for f in raw_fams]
        if not self.families:
            raise ValueError("search_space must declare at least one mechanism family")

        raw_params = raw.get("params")
        if raw_params is None:
            raw_params = {
                k: v for k, v in raw.items() if k not in {"mechanism_families", "families", "constraints"}
            }
        if not isinstance(raw_params, Mapping):
            raise ValueError("search_space['params'] must be a mapping")

        self.params: list[_ParamDef] = []
        for name in sorted(raw_params.keys()):
            self.params.append(_parse_param_def(str(name), raw_params[name]))

        self.feature_dim: int = len(self.families)
        for pdef in self.params:
            if pdef.kind == "choice":
                self.feature_dim += len(pdef.choices)
            else:
                self.feature_dim += 1

    def encode(self, spec: CandidateSpec) -> np.ndarray:
        """Encode (mechanism_family, params) into [0, 1]^D feature space."""
        vec = np.zeros(self.feature_dim, dtype=np.float64)
        idx = 0
        if spec.mechanism_family in self.families:
            vec[self.families.index(spec.mechanism_family)] = 1.0
        idx += len(self.families)

        for pdef in self.params:
            raw_val = spec.params.get(pdef.name)
            if pdef.kind == "float":
                val = float(raw_val) if raw_val is not None else 0.5 * (pdef.low + pdef.high)
                vec[idx] = _norm_numeric(val, pdef.low, pdef.high, pdef.log)
                idx += 1
            elif pdef.kind == "int":
                val = float(raw_val) if raw_val is not None else 0.5 * (pdef.low + pdef.high)
                vec[idx] = _norm_numeric(val, pdef.low, pdef.high, pdef.log)
                idx += 1
            elif pdef.kind == "bool":
                vec[idx] = 1.0 if bool(raw_val) else 0.0
                idx += 1
            else:
                if raw_val in pdef.choices:
                    vec[idx + pdef.choices.index(raw_val)] = 1.0
                idx += len(pdef.choices)
        return np.clip(vec, 0.0, 1.0)

    def centered_encode(self, spec: CandidateSpec) -> np.ndarray:
        """Return feature vector centered to [-1, 1]^D for directional correlation checks."""
        return 2.0 * self.encode(spec) - 1.0

    def sample_params(
        self,
        rng: np.random.Generator,
        unit_overrides: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for pdef in self.params:
            u = (
                float(np.clip(unit_overrides[pdef.name], 0.0, 1.0))
                if unit_overrides is not None and pdef.name in unit_overrides
                else float(rng.random())
            )
            out[pdef.name] = _denorm_param(pdef, u)
        return out

    def params_to_unit(self, params: Mapping[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for pdef in self.params:
            raw_val = params.get(pdef.name)
            if pdef.kind in ("float", "int"):
                val = float(raw_val) if raw_val is not None else 0.5 * (pdef.low + pdef.high)
                out[pdef.name] = _norm_numeric(val, pdef.low, pdef.high, pdef.log)
            elif pdef.kind == "bool":
                out[pdef.name] = 1.0 if bool(raw_val) else 0.0
            else:
                if raw_val in pdef.choices and len(pdef.choices) > 1:
                    out[pdef.name] = pdef.choices.index(raw_val) / (len(pdef.choices) - 1)
                else:
                    out[pdef.name] = 0.0
        return out


def _parse_param_def(name: str, spec: Any) -> _ParamDef:
    if isinstance(spec, Mapping):
        kind = str(spec.get("type", "")).lower()
        if not kind:
            if "choices" in spec or "values" in spec:
                kind = "choice"
            elif "low" in spec or "min" in spec:
                kind = "float"
        if kind == "choice":
            choices = tuple(spec.get("choices") or spec.get("values") or ())
            if not choices:
                raise ValueError(f"Parameter {name!r} choice list is empty")
            return _ParamDef(name=name, kind="choice", choices=choices)
        if kind == "bool":
            return _ParamDef(name=name, kind="bool")
        low = float(spec["low"] if "low" in spec else spec["min"])
        high = float(spec["high"] if "high" in spec else spec["max"])
        if high < low:
            raise ValueError(f"Parameter {name!r} has high < low ({high} < {low})")
        is_log = bool(spec.get("log", False))
        if is_log and low <= 0.0:
            raise ValueError(f"Parameter {name!r} uses log=True with non-positive low={low}")
        if kind not in ("float", "int"):
            raise ValueError(f"Unsupported parameter type {kind!r} for {name!r}")
        return _ParamDef(name=name, kind=kind, low=low, high=high, log=is_log)

    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec):
        low_v, high_v = spec
        kind = "int" if (isinstance(low_v, int) and isinstance(high_v, int)) else "float"
        return _ParamDef(name=name, kind=kind, low=float(low_v), high=float(high_v))

    if isinstance(spec, (list, tuple)) and len(spec) >= 1:
        if all(isinstance(v, bool) for v in spec):
            return _ParamDef(name=name, kind="bool")
        return _ParamDef(name=name, kind="choice", choices=tuple(spec))

    raise ValueError(f"Unrecognized search_space specification for parameter {name!r}: {spec!r}")


def _norm_numeric(value: float, low: float, high: float, is_log: bool) -> float:
    if high <= low:
        return 0.5
    clipped = min(high, max(low, value))
    if is_log:
        return float((math.log(clipped) - math.log(low)) / (math.log(high) - math.log(low)))
    return float((clipped - low) / (high - low))


def _denorm_param(pdef: _ParamDef, u: float) -> Any:
    u_c = min(1.0, max(0.0, float(u)))
    if pdef.kind == "bool":
        return bool(u_c >= 0.5)
    if pdef.kind == "choice":
        idx = min(len(pdef.choices) - 1, int(u_c * len(pdef.choices)))
        return pdef.choices[idx]
    if pdef.log:
        val = math.exp(math.log(pdef.low) + u_c * (math.log(pdef.high) - math.log(pdef.low)))
    else:
        val = pdef.low + u_c * (pdef.high - pdef.low)
    if pdef.kind == "int":
        return int(round(val))
    return round(float(val), 6)


def _pair_correlation(u1: np.ndarray, u2: np.ndarray) -> float:
    """Compute directional Pearson/cosine similarity between two centered feature vectors."""
    if u1.size < 3:
        dist = float(np.linalg.norm(u1 - u2)) / max(1.0, math.sqrt(float(u1.size)) * 2.0)
        return float(max(0.0, 1.0 - dist * 8.0))
    n1 = float(np.linalg.norm(u1))
    n2 = float(np.linalg.norm(u2))
    if n1 < 1e-12 or n2 < 1e-12:
        return 1.0 if (n1 < 1e-12 and n2 < 1e-12) else 0.0
    corr = float(np.dot(u1, u2) / (n1 * n2))
    return float(max(-1.0, min(1.0, corr)))


def _spectral_metrics(matrix: np.ndarray) -> dict[str, Any]:
    """Compute Marchenko-Pastur upper edge and effective rank (eRank) of candidate matrix."""
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        return {
            "e_rank": 1.0 if matrix.shape[0] >= 1 else 0.0,
            "mp_upper": 1.0,
            "n_signal_modes": 0,
            "d_eff": int(matrix.shape[1]) if matrix.ndim == 2 else 0,
            "n_rows": int(matrix.shape[0]) if matrix.ndim == 2 else 0,
        }
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    stds = np.std(centered, axis=0, keepdims=True)
    keep = (stds[0] > 1e-9)
    if not np.any(keep):
        return {
            "e_rank": 1.0,
            "mp_upper": 1.0,
            "n_signal_modes": 0,
            "d_eff": 0,
            "n_rows": int(matrix.shape[0]),
        }
    z = centered[:, keep] / stds[:, keep]
    n_rows, d_eff = z.shape
    singular_vals = np.linalg.svd(z, compute_uv=False)
    eigvals = (singular_vals**2) / max(1, n_rows)
    total_var = float(np.sum(eigvals))
    if total_var <= 1e-15:
        e_rank = 1.0
    else:
        probs = eigvals / total_var
        probs = probs[probs > 1e-15]
        e_rank = float(math.exp(-float(np.sum(probs * np.log(probs)))))
    gamma = float(d_eff) / max(1.0, float(n_rows))
    mp_upper = float((1.0 + math.sqrt(gamma)) ** 2)
    n_signal = int(np.sum(eigvals > mp_upper))
    return {
        "e_rank": round(e_rank, 4),
        "mp_upper": round(mp_upper, 4),
        "n_signal_modes": n_signal,
        "d_eff": int(d_eff),
        "n_rows": int(n_rows),
    }


def _pareto_frontier_records(
    records: Sequence[dict[str, Any]],
    *,
    higher_is_better: bool,
    secondary_higher_is_better: bool,
) -> list[dict[str, Any]]:
    """Compute exact 2D Pareto-nondominated frontier across feasible evaluation records."""
    feasible = [r for r in records if r.get("feasible", False)]
    if not feasible:
        return []
    s1 = 1.0 if higher_is_better else -1.0
    s2 = 1.0 if secondary_higher_is_better else -1.0

    keyed = [
        (s1 * float(r["primary"]), s2 * float(r["secondary"]), r)
        for r in feasible
    ]
    keyed.sort(key=lambda item: (-item[0], -item[1], str(item[2].get("candidate_id", ""))))

    frontier: list[dict[str, Any]] = []
    best_second = -math.inf
    prev_pair: tuple[float, float] | None = None
    for v1, v2, rec in keyed:
        if v2 > best_second + 1e-12:
            frontier.append(rec)
            best_second = v2
            prev_pair = (v1, v2)
        elif prev_pair is not None and abs(v1 - prev_pair[0]) <= 1e-12 and abs(v2 - prev_pair[1]) <= 1e-12:
            frontier.append(rec)
    return frontier


def _is_better(a: float, b: float, higher_is_better: bool) -> bool:
    return (a > b) if higher_is_better else (a < b)


def _rank_key(
    primary: float, secondary: float, higher_is_better: bool, sec_higher: bool
) -> tuple[float, float]:
    s1 = 1.0 if higher_is_better else -1.0
    s2 = 1.0 if sec_higher else -1.0
    return (-s1 * primary, -s2 * secondary)


def _hash_unit_bias(text: str, param_name: str) -> float:
    digest = hashlib.sha256(f"{text}:{param_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / float(2**32 - 1)


def _append_ledger_entry(entries: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    clean = _to_json_native(payload)
    entry_hash = sha256_canonical(clean)
    clean["entry_hash"] = entry_hash
    entries.append(clean)


class PinForgeCompiler:
    """Autonomous cross-silo R&D compiler running the 4-stage inverted AION loop."""

    def __init__(
        self,
        *,
        ortho_corr_threshold: float = 0.92,
        exploit_fraction: float = 0.5,
        desitter_lambda: float = 0.35,
        seed32: bytes | None = None,
        key_id: str = "pinforge-local",
        use_live_arxiv: bool = True,
        arxiv_timeout_s: int = 30,
        parquet_path: str | Path | None = None,
        duckdb_python: str | Path | None = None,
    ) -> None:
        if not (0.0 < ortho_corr_threshold < 1.0):
            raise ValueError("ortho_corr_threshold must lie strictly in (0, 1)")
        if not (0.0 < exploit_fraction < 1.0):
            raise ValueError("exploit_fraction must lie strictly in (0, 1)")
        if desitter_lambda < 0.0:
            raise ValueError("desitter_lambda must be non-negative")
        self.ortho_corr_threshold = float(ortho_corr_threshold)
        self.exploit_fraction = float(exploit_fraction)
        self.desitter_lambda = float(desitter_lambda)
        self._seed32 = seed32
        self._key_id = key_id
        self.use_live_arxiv = bool(use_live_arxiv)
        self.arxiv_timeout_s = int(arxiv_timeout_s)
        self.parquet_path = parquet_path
        self.duckdb_python = duckdb_python

    def forge(
        self,
        mission: BenchmarkMission,
        n_generations: int = 6,
        pop_size: int = 8,
        seed: int = 20261222,
        val_seed: int = 1001,
        test_seed: int | None = None,
    ) -> ForgeReport:
        """Execute all 4 compiler stages and emit an Ed25519/Merkle-sealed ForgeReport."""
        if n_generations < 1:
            raise ValueError("n_generations must be >= 1")
        if pop_size < 2:
            raise ValueError("pop_size must be >= 2")

        t0 = time.monotonic()
        rng = np.random.default_rng(seed)
        space = _NormalizedSpace(mission.search_space())
        resolved_test_seed = (
            test_seed if test_seed is not None else (seed if seed != val_seed else seed + 7919)
        )
        if resolved_test_seed == val_seed:
            resolved_test_seed = val_seed + 7919

        sec_higher = bool(getattr(mission, "secondary_higher_is_better", False))
        query = str(getattr(mission, "inspiration_query", "") or f"{mission.domain} {mission.description}")

        # Stage 1: AutoGenesis outside-field mechanism seeding.
        insp_result = mine_outside_mechanisms(
            query,
            domain=mission.domain,
            max_results=max(6, pop_size),
            allow_parquet=self.use_live_arxiv,
            parquet_path=self.parquet_path,
            duckdb_python=self.duckdb_python,
            timeout_s=self.arxiv_timeout_s,
        )
        inspirations: list[dict[str, Any]] = list(insp_result.get("inspirations", []))
        insp_meta = {
            "status": insp_result.get("status", "unknown"),
            "mode": insp_result.get("mode", "unknown"),
            "corpus_size": int(insp_result.get("corpus_size", 0)),
            "query_terms": list(insp_result.get("query_terms", [])),
            "anchor_categories": list(insp_result.get("anchor_categories", [])),
            "mechanism_terms": list(insp_result.get("mechanism_terms", [])),
            "elapsed_s": float(insp_result.get("elapsed_s", 0.0)),
        }

        ledger_entries: list[dict[str, Any]] = []
        eval_cache: dict[str, dict[str, Any]] = {}
        seen_hashes: set[str] = set()
        tested_val_records: list[dict[str, Any]] = []
        evolved_pool: list[tuple[CandidateSpec, EvalResult, np.ndarray]] = []
        baselines = mission.baseline_specs()
        baselines_val: list[dict[str, Any]] = []
        all_specs_by_id: dict[str, CandidateSpec] = {}
        all_val_by_id: dict[str, dict[str, Any]] = {}
        cand_counter = 0

        def next_id(prefix: str) -> str:
            nonlocal cand_counter
            cand_counter += 1
            return f"{prefix}-{cand_counter:04d}"

        # Evaluate baselines on val split and register them in HoloCode cache.
        for bspec in baselines:
            all_specs_by_id[bspec.candidate_id] = bspec
            bhash = bspec.canonical_hash()
            bres = mission.evaluate(bspec, split="val", seed=val_seed)
            bdict = {**bspec.to_dict(), **bres.to_dict(), "is_baseline": True}
            baselines_val.append(bdict)
            all_val_by_id[bspec.candidate_id] = bdict
            eval_cache[bhash] = bdict
            seen_hashes.add(bhash)
            tested_val_records.append(bdict)
            _append_ledger_entry(
                ledger_entries,
                {
                    "seq": len(ledger_entries),
                    "generation": -1,
                    "status": "baseline_val",
                    "candidate_id": bspec.candidate_id,
                    "canonical_hash": bhash,
                    "mechanism_family": bspec.mechanism_family,
                    "params": bspec.params,
                    "origin": "baseline",
                    "primary": bres.primary,
                    "secondary": bres.secondary,
                    "feasible": bres.feasible,
                    "constraint_violations": bres.constraint_violations,
                    "elapsed_ms": round(float(bres.elapsed_ms), 4),
                },
            )

        generation_stats: list[dict[str, Any]] = []
        total_rejected_clones = 0
        total_cache_hits = 0
        total_infeasible = 0
        total_val_evals = len(baselines)
        exploit_size = max(1, int(round(pop_size * self.exploit_fraction)))

        # Basin tracks verified feasible evolved candidates (plus feasible baselines as initial anchors).
        basin_vectors: list[np.ndarray] = [
            space.centered_encode(b)
            for b, r in zip(baselines, baselines_val)
            if r.get("feasible", False)
        ]

        for gen in range(n_generations):
            n_rej_gen = 0
            n_cache_gen = 0
            n_infeas_gen = 0
            n_eval_gen = 0
            explore_radii: list[float] = []

            if gen == 0:
                proposals = self._seed_autogenesis(
                    space=space,
                    inspirations=inspirations,
                    pop_size=pop_size,
                    rng=rng,
                    next_id=next_id,
                )
                exploit_count_gen = 0
                explore_count_gen = len(proposals)
            else:
                feasible_pool = [item for item in evolved_pool if item[1].feasible]
                feasible_pool.sort(
                    key=lambda item: _rank_key(
                        item[1].primary, item[1].secondary, mission.higher_is_better, sec_higher
                    )
                )
                exploit_basin = feasible_pool[:exploit_size]
                if not exploit_basin:
                    # Fallback if no feasible evolved candidate exists yet: re-seed broadly.
                    proposals = self._seed_autogenesis(
                        space=space,
                        inspirations=inspirations,
                        pop_size=pop_size,
                        rng=rng,
                        next_id=next_id,
                        generation=gen,
                    )
                    exploit_count_gen = 0
                    explore_count_gen = len(proposals)
                else:
                    n_exploit_prop = min(exploit_size, max(1, pop_size // 2))
                    n_explore_prop = pop_size - n_exploit_prop
                    exploit_props = self._propose_exploit(
                        space=space,
                        basin=exploit_basin,
                        count=n_exploit_prop,
                        generation=gen,
                        rng=rng,
                        next_id=next_id,
                    )
                    explore_props, radii = self._propose_desitter_explore(
                        space=space,
                        basin=exploit_basin,
                        seen_vectors=basin_vectors,
                        count=n_explore_prop,
                        generation=gen,
                        rng=rng,
                        next_id=next_id,
                    )
                    explore_radii.extend(radii)
                    proposals = exploit_props + explore_props
                    exploit_count_gen = len(exploit_props)
                    explore_count_gen = len(explore_props)

            # Stage 2: OrthoCascade anti-groupthink filter + HoloCode hash deduplication.
            accepted_specs: list[CandidateSpec] = []
            accepted_vecs: list[np.ndarray] = []
            reference_vecs: list[tuple[str, np.ndarray]] = [
                (b.candidate_id, space.centered_encode(b)) for b in baselines
            ]
            for prev_spec, _, prev_u in evolved_pool[-max(pop_size * 2, 12) :]:
                reference_vecs.append((prev_spec.candidate_id, prev_u))

            for raw_prop in proposals:
                cand = raw_prop
                accepted = False
                for attempt in range(7):
                    chash = cand.canonical_hash()
                    if chash in seen_hashes:
                        n_cache_gen += 1
                        total_cache_hits += 1
                        prev_status = (
                            "cache_hit_dead_end"
                            if not eval_cache.get(chash, {}).get("feasible", True)
                            else "cache_hit_seen"
                        )
                        _append_ledger_entry(
                            ledger_entries,
                            {
                                "seq": len(ledger_entries),
                                "generation": gen,
                                "status": prev_status,
                                "candidate_id": cand.candidate_id,
                                "canonical_hash": chash,
                                "mechanism_family": cand.mechanism_family,
                                "params": cand.params,
                                "origin": cand.origin,
                                "skipped_re_eval": True,
                            },
                        )
                        cand = self._orthogonal_jump(
                            space=space,
                            avoid_vecs=[v for _, v in reference_vecs] + accepted_vecs,
                            avoid_family=cand.mechanism_family,
                            generation=gen,
                            parent_id=cand.candidate_id,
                            rng=rng,
                            next_id=next_id,
                            attempt=attempt + 1,
                        )
                        continue

                    u_vec = space.centered_encode(cand)
                    max_corr = -1.0
                    clone_of = ""
                    compare_pool = reference_vecs + [
                        (s.candidate_id, v) for s, v in zip(accepted_specs, accepted_vecs)
                    ]
                    for ref_id, ref_vec in compare_pool:
                        corr = abs(_pair_correlation(u_vec, ref_vec))
                        if corr > max_corr:
                            max_corr = corr
                            clone_of = ref_id

                    if compare_pool and max_corr > self.ortho_corr_threshold and attempt < 6:
                        n_rej_gen += 1
                        total_rejected_clones += 1
                        _append_ledger_entry(
                            ledger_entries,
                            {
                                "seq": len(ledger_entries),
                                "generation": gen,
                                "status": "rejected_ortho_clone",
                                "candidate_id": cand.candidate_id,
                                "canonical_hash": chash,
                                "mechanism_family": cand.mechanism_family,
                                "params": cand.params,
                                "origin": cand.origin,
                                "max_abs_corr": round(float(max_corr), 5),
                                "clone_of": clone_of,
                            },
                        )
                        cand = self._orthogonal_jump(
                            space=space,
                            avoid_vecs=[v for _, v in compare_pool],
                            avoid_family=cand.mechanism_family,
                            generation=gen,
                            parent_id=cand.candidate_id,
                            rng=rng,
                            next_id=next_id,
                            attempt=attempt + 1,
                        )
                        continue

                    accepted_specs.append(cand)
                    accepted_vecs.append(u_vec)
                    accepted = True
                    break

                if not accepted:
                    continue

            # Stage 3b: PerelmanGate evaluation strictly on val split.
            gen_matrix_rows: list[np.ndarray] = []
            gen_best_val: float | None = None
            for spec, u_vec in zip(accepted_specs, accepted_vecs):
                chash = spec.canonical_hash()
                if chash in seen_hashes:
                    n_cache_gen += 1
                    total_cache_hits += 1
                    continue
                res = mission.evaluate(spec, split="val", seed=val_seed)
                n_eval_gen += 1
                total_val_evals += 1
                rec = {**spec.to_dict(), **res.to_dict(), "is_baseline": False}
                seen_hashes.add(chash)
                eval_cache[chash] = rec
                all_specs_by_id[spec.candidate_id] = spec
                all_val_by_id[spec.candidate_id] = rec
                tested_val_records.append(rec)
                evolved_pool.append((spec, res, u_vec))
                gen_matrix_rows.append(space.encode(spec))

                if res.feasible:
                    basin_vectors.append(u_vec)
                    if gen_best_val is None or _is_better(
                        res.primary, gen_best_val, mission.higher_is_better
                    ):
                        gen_best_val = float(res.primary)
                    entry_status = "evaluated_feasible"
                else:
                    n_infeas_gen += 1
                    total_infeasible += 1
                    entry_status = "infeasible_dead_end"

                _append_ledger_entry(
                    ledger_entries,
                    {
                        "seq": len(ledger_entries),
                        "generation": gen,
                        "status": entry_status,
                        "candidate_id": spec.candidate_id,
                        "canonical_hash": chash,
                        "mechanism_family": spec.mechanism_family,
                        "params": spec.params,
                        "origin": spec.origin,
                        "parent_id": spec.parent_id,
                        "inspiration_id": spec.inspiration_id,
                        "primary": res.primary,
                        "secondary": res.secondary,
                        "feasible": res.feasible,
                        "constraint_violations": res.constraint_violations,
                        "elapsed_ms": round(float(res.elapsed_ms), 4),
                    },
                )

            spec_mat = np.vstack(gen_matrix_rows) if gen_matrix_rows else np.zeros((0, space.feature_dim))
            spectral = _spectral_metrics(spec_mat)
            feasible_so_far = [r["primary"] for r in tested_val_records if r.get("feasible")]
            overall_best_val = (
                (max(feasible_so_far) if mission.higher_is_better else min(feasible_so_far))
                if feasible_so_far
                else None
            )
            generation_stats.append(
                {
                    "generation": gen,
                    "n_proposed": len(proposals),
                    "n_evaluated": n_eval_gen,
                    "n_rejected_clones": n_rej_gen,
                    "n_cache_hits": n_cache_gen,
                    "n_infeasible": n_infeas_gen,
                    "exploit_size": exploit_count_gen,
                    "explore_size": explore_count_gen,
                    "mean_desitter_radius": round(
                        float(np.mean(explore_radii)) if explore_radii else 0.0, 4
                    ),
                    "gen_best_val_primary": _to_json_native(gen_best_val),
                    "overall_best_val_primary": _to_json_native(overall_best_val),
                    "e_rank": spectral["e_rank"],
                    "mp_upper": spectral["mp_upper"],
                    "n_signal_modes": spectral["n_signal_modes"],
                    "d_eff": spectral["d_eff"],
                }
            )

        # Select winning evolved feasible candidate strictly from val split.
        feasible_evolved = [item for item in evolved_pool if item[1].feasible]
        winner_is_evolved = True
        if feasible_evolved:
            feasible_evolved.sort(
                key=lambda item: _rank_key(
                    item[1].primary, item[1].secondary, mission.higher_is_better, sec_higher
                )
            )
            winner_spec = feasible_evolved[0][0]
            winner_val_dict = all_val_by_id[winner_spec.candidate_id]
        else:
            winner_is_evolved = False
            feasible_any = [r for r in tested_val_records if r.get("feasible")]
            if feasible_any:
                feasible_any.sort(
                    key=lambda r: _rank_key(
                        float(r["primary"]), float(r["secondary"]), mission.higher_is_better, sec_higher
                    )
                )
                winner_spec = all_specs_by_id[feasible_any[0]["candidate_id"]]
                winner_val_dict = feasible_any[0]
            else:
                # Last-resort deterministic fallback if all evaluations violated constraints.
                ranked_all = sorted(
                    tested_val_records,
                    key=lambda r: (
                        len(r.get("constraint_violations", [])),
                        _rank_key(
                            float(r["primary"]), float(r["secondary"]), mission.higher_is_better, sec_higher
                        ),
                    ),
                )
                winner_spec = all_specs_by_id[ranked_all[0]["candidate_id"]]
                winner_val_dict = ranked_all[0]

        # Stage 4: Single-shot evaluation on UNSEEN held-out split="test".
        test_called_ids: set[str] = set()
        test_eval_calls = 0

        def eval_test_once(spec: CandidateSpec) -> EvalResult:
            nonlocal test_eval_calls
            if spec.candidate_id in test_called_ids:
                raise RuntimeError(
                    f"Single-shot test invariant violated for candidate {spec.candidate_id!r}"
                )
            test_called_ids.add(spec.candidate_id)
            test_eval_calls += 1
            return mission.evaluate(spec, split="test", seed=resolved_test_seed)

        winner_test_res = eval_test_once(winner_spec)
        winner_test_dict = {
            **winner_spec.to_dict(),
            **winner_test_res.to_dict(),
            "is_baseline": not winner_is_evolved,
        }
        _append_ledger_entry(
            ledger_entries,
            {
                "seq": len(ledger_entries),
                "generation": n_generations,
                "status": "final_test_winner",
                "candidate_id": winner_spec.candidate_id,
                "canonical_hash": winner_spec.canonical_hash(),
                "mechanism_family": winner_spec.mechanism_family,
                "params": winner_spec.params,
                "split": "test",
                "test_seed": resolved_test_seed,
                "primary": winner_test_res.primary,
                "secondary": winner_test_res.secondary,
                "feasible": winner_test_res.feasible,
                "elapsed_ms": round(float(winner_test_res.elapsed_ms), 4),
            },
        )

        baselines_test: list[dict[str, Any]] = []
        significance_vs_baselines: dict[str, dict[str, Any]] = {}
        for bspec in baselines:
            if bspec.candidate_id == winner_spec.candidate_id:
                btest_res = winner_test_res
            else:
                btest_res = eval_test_once(bspec)
            btest_dict = {**bspec.to_dict(), **btest_res.to_dict(), "is_baseline": True}
            baselines_test.append(btest_dict)
            sig_raw = mission.pair_significance(winner_test_res.raw_outcomes, btest_res.raw_outcomes)
            significance_vs_baselines[bspec.candidate_id] = _to_json_native(sig_raw)
            if bspec.candidate_id != winner_spec.candidate_id:
                _append_ledger_entry(
                    ledger_entries,
                    {
                        "seq": len(ledger_entries),
                        "generation": n_generations,
                        "status": "final_test_baseline",
                        "candidate_id": bspec.candidate_id,
                        "canonical_hash": bspec.canonical_hash(),
                        "mechanism_family": bspec.mechanism_family,
                        "params": bspec.params,
                        "split": "test",
                        "test_seed": resolved_test_seed,
                        "primary": btest_res.primary,
                        "secondary": btest_res.secondary,
                        "feasible": btest_res.feasible,
                        "elapsed_ms": round(float(btest_res.elapsed_ms), 4),
                    },
                )

        pareto_frontier = _pareto_frontier_records(
            tested_val_records,
            higher_is_better=mission.higher_is_better,
            secondary_higher_is_better=sec_higher,
        )

        best_base_test = max(
            baselines_test,
            key=lambda r: float(r["primary"]) if mission.higher_is_better else -float(r["primary"]),
        ) if baselines_test else None

        beat_best_base_test = False
        delta_vs_best_base_test: float | None = None
        if best_base_test is not None:
            w_p = float(winner_test_res.primary)
            b_p = float(best_base_test["primary"])
            delta_vs_best_base_test = round(w_p - b_p, 8)
            beat_best_base_test = _is_better(w_p, b_p, mission.higher_is_better)

        full_mat = (
            np.vstack([space.encode(s) for s, _, _ in evolved_pool])
            if evolved_pool
            else np.zeros((0, space.feature_dim))
        )
        overall_spectral = _spectral_metrics(full_mat)

        summary = {
            "total_ledger_entries": len(ledger_entries),
            "total_val_evals": total_val_evals,
            "test_eval_calls": test_eval_calls,
            "single_shot_test_invariant": test_eval_calls <= len(baselines) + 1,
            "total_rejected_ortho_clones": total_rejected_clones,
            "total_cache_hits_skipped": total_cache_hits,
            "total_infeasible_dead_ends": total_infeasible,
            "pareto_frontier_size": len(pareto_frontier),
            "overall_e_rank": overall_spectral["e_rank"],
            "overall_mp_upper": overall_spectral["mp_upper"],
            "winner_is_evolved": winner_is_evolved,
            "winner_id": winner_spec.candidate_id,
            "winner_test_primary": _to_json_native(winner_test_res.primary),
            "winner_test_secondary": _to_json_native(winner_test_res.secondary),
            "best_baseline_id": best_base_test["candidate_id"] if best_base_test else None,
            "best_baseline_test_primary": best_base_test["primary"] if best_base_test else None,
            "delta_vs_best_baseline_test": delta_vs_best_base_test,
            "beat_best_baseline_test": beat_best_base_test,
            "val_seed": int(val_seed),
            "test_seed": int(resolved_test_seed),
            "ortho_corr_threshold": self.ortho_corr_threshold,
            "desitter_lambda": self.desitter_lambda,
            "n_inspirations": len(inspirations),
            "inspiration_mode": insp_meta["mode"],
        }

        elapsed_s = round(time.monotonic() - t0, 4)
        unsigned_report = _to_json_native(
            {
                "schema_version": "pinforge-report-1.0",
                "mission_name": mission.name,
                "domain": mission.domain,
                "description": mission.description,
                "primary_metric": mission.primary_metric,
                "higher_is_better": bool(mission.higher_is_better),
                "secondary_metric": mission.secondary_metric,
                "secondary_higher_is_better": sec_higher,
                "seed": int(seed),
                "n_generations": int(n_generations),
                "pop_size": int(pop_size),
                "inspirations": inspirations,
                "inspiration_meta": insp_meta,
                "baselines_val": baselines_val,
                "winner_spec": winner_spec.to_dict(),
                "winner_val": winner_val_dict,
                "winner_test": winner_test_dict,
                "baselines_test": baselines_test,
                "significance_vs_baselines": significance_vs_baselines,
                "pareto_frontier": pareto_frontier,
                "generation_stats": generation_stats,
                "ledger_entries": ledger_entries,
                "summary": summary,
                "elapsed_s": elapsed_s,
            }
        )
        sealed = seal_ledger(unsigned_report, seed32=self._seed32, key_id=self._key_id)

        return ForgeReport(
            mission_name=sealed["mission_name"],
            domain=sealed["domain"],
            description=sealed["description"],
            primary_metric=sealed["primary_metric"],
            higher_is_better=sealed["higher_is_better"],
            secondary_metric=sealed["secondary_metric"],
            secondary_higher_is_better=sealed["secondary_higher_is_better"],
            seed=sealed["seed"],
            n_generations=sealed["n_generations"],
            pop_size=sealed["pop_size"],
            inspirations=sealed["inspirations"],
            inspiration_meta=sealed["inspiration_meta"],
            baselines_val=sealed["baselines_val"],
            winner_spec=sealed["winner_spec"],
            winner_val=sealed["winner_val"],
            winner_test=sealed["winner_test"],
            baselines_test=sealed["baselines_test"],
            significance_vs_baselines=sealed["significance_vs_baselines"],
            pareto_frontier=sealed["pareto_frontier"],
            generation_stats=sealed["generation_stats"],
            ledger_entries=sealed["ledger_entries"],
            summary=sealed["summary"],
            merkle_root=sealed["merkle_root"],
            crypto_envelope=sealed["crypto_envelope"],
            elapsed_s=sealed["elapsed_s"],
        )

    def _seed_autogenesis(
        self,
        *,
        space: _NormalizedSpace,
        inspirations: Sequence[Mapping[str, Any]],
        pop_size: int,
        rng: np.random.Generator,
        next_id: Any,
        generation: int = 0,
    ) -> list[CandidateSpec]:
        """Generate stratified cross-family initial candidates biased by outside-field bridges."""
        n_params = len(space.params)
        lhs_grid = np.zeros((pop_size, n_params), dtype=np.float64)
        for j in range(n_params):
            perm = rng.permutation(pop_size)
            jitter = rng.random(pop_size)
            lhs_grid[:, j] = (perm + jitter) / float(pop_size)

        specs: list[CandidateSpec] = []
        for idx in range(pop_size):
            fam = space.families[idx % len(space.families)]
            insp = inspirations[idx % len(inspirations)] if inspirations else None
            insp_id = str(insp.get("paper_id")) if insp and insp.get("paper_id") else None
            overrides: dict[str, float] = {}
            for j, pdef in enumerate(space.params):
                base_u = float(lhs_grid[idx, j])
                if insp is not None:
                    shift = (_hash_unit_bias(insp_id or "", pdef.name) - 0.5) * 0.25
                    overrides[pdef.name] = float((base_u + shift) % 1.0)
                else:
                    overrides[pdef.name] = base_u
            specs.append(
                CandidateSpec(
                    candidate_id=next_id("ag"),
                    mechanism_family=fam,
                    params=space.sample_params(rng, overrides),
                    generation=generation,
                    inspiration_id=insp_id,
                    origin="autogenesis" if insp_id else "seed",
                )
            )
        return specs

    def _propose_exploit(
        self,
        *,
        space: _NormalizedSpace,
        basin: Sequence[tuple[CandidateSpec, EvalResult, np.ndarray]],
        count: int,
        generation: int,
        rng: np.random.Generator,
        next_id: Any,
    ) -> list[CandidateSpec]:
        """Local refinement around verified feasible exploitation basin performers."""
        out: list[CandidateSpec] = []
        scale = max(0.08, 0.28 * (0.82**generation))
        for idx in range(count):
            parent_spec, _, _ = basin[idx % len(basin)]
            units = space.params_to_unit(parent_spec.params)
            mutated: dict[str, float] = {}
            for pdef in space.params:
                u = units[pdef.name]
                if pdef.kind == "bool":
                    mutated[pdef.name] = (1.0 - u) if rng.random() < 0.22 else u
                elif pdef.kind == "choice":
                    mutated[pdef.name] = float(rng.random()) if rng.random() < 0.28 else u
                else:
                    mutated[pdef.name] = float(np.clip(u + rng.normal(0.0, scale), 0.0, 1.0))
            fam = parent_spec.mechanism_family
            if len(space.families) > 1 and rng.random() < 0.18:
                other_fams = [f for f in space.families if f != fam]
                fam = other_fams[int(rng.integers(0, len(other_fams)))]
            out.append(
                CandidateSpec(
                    candidate_id=next_id("ex"),
                    mechanism_family=fam,
                    params=space.sample_params(rng, mutated),
                    generation=generation,
                    parent_id=parent_spec.candidate_id,
                    inspiration_id=parent_spec.inspiration_id,
                    origin="exploit",
                )
            )
        return out

    def _propose_desitter_explore(
        self,
        *,
        space: _NormalizedSpace,
        basin: Sequence[tuple[CandidateSpec, EvalResult, np.ndarray]],
        seen_vectors: Sequence[np.ndarray],
        count: int,
        generation: int,
        rng: np.random.Generator,
        next_id: Any,
    ) -> tuple[list[CandidateSpec], list[float]]:
        """Curvature-repelled DeSitter shell proposals resisting basin collapse."""
        if count <= 0:
            return [], []
        anchors = np.vstack(seen_vectors) if seen_vectors else np.zeros((1, space.feature_dim))
        sigma2 = max(0.25, 0.45 * float(space.feature_dim))
        basin_fams = {s.mechanism_family for s, _, _ in basin}
        underused = [f for f in space.families if f not in basin_fams] or list(space.families)

        selected: list[CandidateSpec] = []
        radii: list[float] = []
        for idx in range(count):
            n_trial = 14
            best_spec: CandidateSpec | None = None
            best_energy = math.inf
            best_radius = 0.0
            for _ in range(n_trial):
                if idx % 2 == 0 and len(basin) >= 2:
                    p1 = basin[int(rng.integers(0, len(basin)))][0]
                    p2 = basin[int(rng.integers(0, len(basin)))][0]
                    u1 = space.params_to_unit(p1.params)
                    u2 = space.params_to_unit(p2.params)
                    overrides = {
                        pdef.name: float(
                            np.clip(
                                0.5 * (u1[pdef.name] + u2[pdef.name]) + rng.normal(0.0, 0.35),
                                0.0,
                                1.0,
                            )
                        )
                        for pdef in space.params
                    }
                    fam = underused[int(rng.integers(0, len(underused)))]
                    parent_id = p1.candidate_id
                else:
                    overrides = {pdef.name: float(rng.random()) for pdef in space.params}
                    fam = space.families[int(rng.integers(0, len(space.families)))]
                    parent_id = basin[0][0].candidate_id
                trial = CandidateSpec(
                    candidate_id="trial",
                    mechanism_family=fam,
                    params=space.sample_params(rng, overrides),
                    generation=generation,
                    parent_id=parent_id,
                    origin="desitter_explore",
                )
                u_vec = space.centered_encode(trial)
                dists2 = np.sum((anchors - u_vec) ** 2, axis=1)
                repulsion = float(np.sum(np.exp(-dists2 / (2.0 * sigma2))))
                nn_radius = float(math.sqrt(float(np.min(dists2))))
                # Lower energy = farther from collapsed basin centers.
                energy = self.desitter_lambda * repulsion - 0.15 * nn_radius
                if energy < best_energy:
                    best_energy = energy
                    best_radius = nn_radius
                    best_spec = trial
            assert best_spec is not None
            final_spec = CandidateSpec(
                candidate_id=next_id("ds"),
                mechanism_family=best_spec.mechanism_family,
                params=best_spec.params,
                generation=generation,
                parent_id=best_spec.parent_id,
                origin="desitter_explore",
            )
            selected.append(final_spec)
            radii.append(best_radius)
            anchors = np.vstack([anchors, space.centered_encode(final_spec)])
        return selected, radii

    def _orthogonal_jump(
        self,
        *,
        space: _NormalizedSpace,
        avoid_vecs: Sequence[np.ndarray],
        avoid_family: str,
        generation: int,
        parent_id: str,
        rng: np.random.Generator,
        next_id: Any,
        attempt: int,
    ) -> CandidateSpec:
        """Replace a correlated clone with an orthogonal mechanism-family jump."""
        alt_fams = [f for f in space.families if f != avoid_family] or list(space.families)
        fam = alt_fams[(attempt - 1 + int(rng.integers(0, len(alt_fams)))) % len(alt_fams)]

        best_params: dict[str, Any] | None = None
        best_max_corr = 2.0
        for _ in range(12):
            overrides = {pdef.name: float(rng.random()) for pdef in space.params}
            params = space.sample_params(rng, overrides)
            probe = CandidateSpec(
                candidate_id="jump-probe",
                mechanism_family=fam,
                params=params,
                generation=generation,
                parent_id=parent_id,
                origin="ortho_jump",
            )
            u_vec = space.centered_encode(probe)
            max_c = (
                max(abs(_pair_correlation(u_vec, rv)) for rv in avoid_vecs)
                if avoid_vecs
                else 0.0
            )
            if max_c < best_max_corr:
                best_max_corr = max_c
                best_params = params
        assert best_params is not None
        return CandidateSpec(
            candidate_id=next_id("oj"),
            mechanism_family=fam,
            params=best_params,
            generation=generation,
            parent_id=parent_id,
            origin="ortho_jump",
        )


class RosenbrockParetoMission(BenchmarkMission):
    """Fast built-in 4D Rosenbrock valley + cost-tradeoff mission for compiler self-tests."""

    name = "rosenbrock_pareto"
    domain = "continuous_optimization"
    description = (
        "Minimize 4D coupled Rosenbrock valley loss under an energy feasibility gate "
        "while balancing compute cost across naive, preconditioned, and cavity-damped steps."
    )
    primary_metric = "mean_loss"
    higher_is_better = False
    secondary_metric = "compute_cost"
    secondary_higher_is_better = False
    inspiration_query = "nonconvex valley optimization damping preconditioner cavity landscape"

    def __init__(self, n_val_instances: int = 24, n_test_instances: int = 40) -> None:
        self.n_val_instances = int(n_val_instances)
        self.n_test_instances = int(n_test_instances)

    def baseline_specs(self) -> list[CandidateSpec]:
        return [
            CandidateSpec(
                candidate_id="base_naive_gd",
                mechanism_family="gradient_naive",
                params={"step_size": 0.0012, "damping": 0.0, "n_steps": 18, "curvature_gain": 0.0},
                origin="baseline",
            ),
            CandidateSpec(
                candidate_id="base_precond_default",
                mechanism_family="spectral_precond",
                params={"step_size": 0.0020, "damping": 0.15, "n_steps": 24, "curvature_gain": 0.35},
                origin="baseline",
            ),
        ]

    def search_space(self) -> dict[str, Any]:
        return {
            "mechanism_families": ["gradient_naive", "spectral_precond", "cavity_damped"],
            "params": {
                "step_size": {"type": "float", "low": 0.0005, "high": 0.015, "log": True},
                "damping": {"type": "float", "low": 0.0, "high": 0.9},
                "n_steps": {"type": "int", "low": 10, "high": 80},
                "curvature_gain": {"type": "float", "low": 0.0, "high": 1.0},
            },
        }

    @staticmethod
    def _rosenbrock_val_grad(x: np.ndarray, a: float, b: float) -> tuple[float, np.ndarray]:
        val = 0.0
        grad = np.zeros_like(x)
        for i in range(len(x) - 1):
            t1 = a - x[i]
            t2 = x[i + 1] - x[i] ** 2
            val += t1 * t1 + b * t2 * t2
            grad[i] += -2.0 * t1 - 4.0 * b * x[i] * t2
            grad[i + 1] += 2.0 * b * t2
        return float(val), grad

    def evaluate(self, candidate: CandidateSpec, split: str = "val", seed: int = 0) -> EvalResult:
        if split not in ("val", "test"):
            raise ValueError(f"Unsupported split {split!r}; expected 'val' or 'test'")
        t0 = time.monotonic()
        n_inst = self.n_val_instances if split == "val" else self.n_test_instances
        split_offset = 100_003 if split == "val" else 200_003
        rng = np.random.default_rng(seed + split_offset)

        lr = float(candidate.params["step_size"])
        damping = float(candidate.params["damping"])
        n_steps = int(candidate.params["n_steps"])
        curv_gain = float(candidate.params["curvature_gain"])
        fam = candidate.mechanism_family

        # Hard PerelmanGate feasibility constraints.
        violations: list[str] = []
        if n_steps > 70 and damping < 0.05:
            violations.append("high_steps_without_damping")
        if lr > 0.012 and fam == "gradient_naive":
            violations.append("unstable_naive_step_size")

        losses = np.zeros(n_inst, dtype=np.float64)
        for idx in range(n_inst):
            a = 1.0 + float(rng.normal(0.0, 0.08))
            b = 85.0 + float(rng.uniform(-10.0, 15.0))
            x = rng.uniform(-1.3, 1.3, size=4)
            vel = np.zeros(4, dtype=np.float64)
            diag_h = np.ones(4, dtype=np.float64)
            for _ in range(n_steps):
                _, grad = self._rosenbrock_val_grad(x, a, b)
                grad = np.clip(grad, -250.0, 250.0)
                if fam == "gradient_naive":
                    step = lr * grad
                elif fam == "spectral_precond":
                    diag_h = 0.8 * diag_h + 0.2 * (grad * grad)
                    pre = 1.0 / (1.0 + curv_gain * np.sqrt(diag_h))
                    vel = damping * vel + (1.0 - damping) * (pre * grad)
                    step = lr * 18.0 * vel
                else:
                    # cavity_damped: stabilized diagonal curvature + adaptive cavity damping.
                    diag_h = 0.75 * diag_h + 0.25 * (grad * grad)
                    pre = 1.0 / (0.35 + (0.65 + curv_gain) * np.sqrt(diag_h))
                    cavity = damping * vel + (1.0 - damping) * np.tanh(pre * grad)
                    vel = cavity
                    step = lr * 22.0 * cavity
                x = np.clip(x - step, -2.5, 2.5)
            final_val, _ = self._rosenbrock_val_grad(x, a, b)
            losses[idx] = final_val

        mean_loss = float(np.mean(losses))
        fam_mult = 1.0 if fam == "gradient_naive" else (1.2 if fam == "spectral_precond" else 1.35)
        compute_cost = float(n_steps * fam_mult)
        feasible = len(violations) == 0 and math.isfinite(mean_loss)
        return EvalResult(
            candidate_id=candidate.candidate_id,
            split=split,
            seed=seed,
            primary=round(mean_loss, 6),
            secondary=round(compute_cost, 4),
            feasible=feasible,
            constraint_violations=violations,
            metrics={
                "median_loss": round(float(np.median(losses)), 6),
                "std_loss": round(float(np.std(losses)), 6),
                "n_instances": n_inst,
            },
            raw_outcomes=losses,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
        )

    def pair_significance(self, winner_raw: Any, baseline_raw: Any) -> dict[str, Any]:
        w = np.asarray(winner_raw, dtype=np.float64)
        b = np.asarray(baseline_raw, dtype=np.float64)
        diff = w - b
        if diff.size == 0 or np.allclose(diff, 0.0):
            return {
                "test": "wilcoxon_signed_rank",
                "n_pairs": int(diff.size),
                "statistic": 0.0,
                "p_value": 1.0,
                "mean_diff": 0.0,
                "significant_0_05": False,
            }
        res = stats.wilcoxon(w, b, zero_method="wilcox", alternative="less")
        p_val = float(res.pvalue)
        return {
            "test": "wilcoxon_signed_rank_less",
            "n_pairs": int(diff.size),
            "statistic": round(float(res.statistic), 6),
            "p_value": float(p_val),
            "mean_diff": round(float(np.mean(diff)), 6),
            "significant_0_05": bool(p_val < 0.05),
        }
