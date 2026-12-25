"""Exact Bravyi et al. (Nature 2024, arXiv:2308.07915) full circuit-level Stim circuits.

Constructs depth-7 CNOT syndrome-extraction circuits with uniform circuit-level
depolarizing noise for IBM Bivariate Bicycle qLDPC codes:
  - [[72, 12, 6]]   (l=6,  m=6,  144 physical qubits, R=6 rounds)
  - [[90, 8, 10]]   (l=15, m=3,  180 physical qubits, R=10 rounds)
  - [[108, 8, 10]]  (l=9,  m=6,  216 physical qubits, R=10 rounds)
  - [[144, 12, 12]] (l=12, m=6,  288 physical qubits, R=12 rounds, "Gross Code")
  - [[288, 12, 18]] (l=12, m=12, 576 physical qubits, R=18 rounds, "Two-Gross Code")

As of PinForge v1.6.0, ``DEFAULT_DEPTH7_SCHEDULE`` uses the SeamForge v0.3.0
Lean-verified ``SEAMFORGE_V03_OPT_SCHEDULE`` (``Pi_hook_TO = 0`` across all 5 BB
codes, zero mid-circuit ancilla idle, certified circuit distance
``d_Z = d_X = 6 / 10 / 11`` on ``bb_72 / bb_108 / gross_144``). The original
v1.2-v1.5 schedule is preserved verbatim as ``LEGACY_V15_DEPTH7_SCHEDULE``
(``"legacy-v15"``) for exact reproducibility of sealed Receipts #1-#12, alongside
IBM's exact Nature 2024 schedule ``IBM_BRAVYI_NATURE2024_SCHEDULE``
(``"ibm-bravyi"``).

All registered schedules preserve exact pairwise CSS commutation across all 9
(A_p, B_q) monomial intersections at every round, yield 0 non-deterministic
detectors in noiseless ``circuit.detector_error_model()``, and encode all k
independent logical Z observables verified over GF(2):
  - H_X @ H_Z.T == 0 (mod 2)
  - H_X @ L_Z.T == 0 (mod 2)
  - rank([H_Z; L_Z]) == rank(H_Z) + k (mod 2)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import stim
from scipy.sparse import csc_matrix

from pinforge.missions.qldpc_gross import (
    BB_CODE_SPECS,
    BivariateBicycleCode,
    _cyclic_shift_matrix,
    build_bb_code,
    gf2_rank,
)
from pinforge.missions.stim_qec import wilson_ci_95

Depth7Schedule = tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
]

# SeamForge v0.3.0 Lean-verified hook-safe optimal depth-7 CNOT schedule (tX_A, tX_B, tZ_B, tZ_A):
#   - X-ancillas act in rounds {2..7} (idle round 1); Z-ancillas act in rounds {1..6} (idle round 7).
#   - Zero mid-circuit ancilla idle, zero qubit collisions, exact CSS commutation.
#   - Pi_hook_TO = 0 across all 5 BB codes; exact circuit distance d_Z = d_X = 6 / 8 / 10 / 11
#     on bb_72 / bb_90 / bb_108 / gross_144.
SEAMFORGE_V03_OPT_SCHEDULE: Depth7Schedule = (
    (4, 3, 5),  # X-check -> L via A_1, A_2, A_3
    (6, 7, 2),  # X-check -> R via B_1, B_2, B_3
    (2, 1, 6),  # L -> Z-check via B_1^T, B_2^T, B_3^T
    (3, 4, 5),  # R -> Z-check via A_1^T, A_2^T, A_3^T
)

# Exact IBM Bravyi et al. (Nature 2024, arXiv:2308.07915) depth-7 schedule:
#   - Zero mid-circuit ancilla idle (X idle round 1, Z idle round 7), Pi_hook_TO = 0 on all 5 codes.
#   - Certified circuit distance d_Z = d_X = 6 / 8 / 8 / 10 on bb_72 / bb_90 / bb_108 / gross_144.
IBM_BRAVYI_NATURE2024_SCHEDULE: Depth7Schedule = (
    (6, 2, 7),  # X-check -> L via A_1, A_2, A_3
    (4, 3, 5),  # X-check -> R via B_1, B_2, B_3
    (3, 4, 5),  # L -> Z-check via B_1^T, B_2^T, B_3^T
    (1, 6, 2),  # R -> Z-check via A_1^T, A_2^T, A_3^T
)

# Legacy PinForge v1.2-v1.5 default depth-7 CNOT schedule:
#   - Preserved verbatim for 100% reproducibility of sealed Receipts #1-#12.
#   - Note: suffers weight-2 hook collapse (d_Z = d_X = 3 / 8 / 7 / 6 on bb_72 / bb_90 / bb_108 / gross_144).
LEGACY_V15_DEPTH7_SCHEDULE: Depth7Schedule = (
    (2, 4, 6),  # X-check -> L via A_1, A_2, A_3
    (3, 5, 7),  # X-check -> R via B_1, B_2, B_3
    (5, 3, 1),  # L -> Z-check via B_1^T, B_2^T, B_3^T
    (6, 4, 2),  # R -> Z-check via A_1^T, A_2^T, A_3^T
)

# Alternate block-interleaved depth-7 schedule kept for reference / ablation (d_Z = d_X = 6 / 8 / 8 / 8).
BLOCK_DEPTH7_SCHEDULE: Depth7Schedule = (
    (2, 6, 7),
    (3, 4, 5),
    (3, 4, 5),
    (6, 1, 2),
)

# Recommended default schedule for fresh PinForge v1.6.0 circuit generation.
DEFAULT_DEPTH7_SCHEDULE: Depth7Schedule = SEAMFORGE_V03_OPT_SCHEDULE

DEPTH7_SCHEDULES: dict[str, Depth7Schedule] = {
    "seamforge-v03-opt": SEAMFORGE_V03_OPT_SCHEDULE,
    "ibm-bravyi": IBM_BRAVYI_NATURE2024_SCHEDULE,
    "legacy-v15": LEGACY_V15_DEPTH7_SCHEDULE,
    "block": BLOCK_DEPTH7_SCHEDULE,
}

_DEPTH7_SCHEDULE_ALIASES: dict[str, str] = {
    "default": "seamforge-v03-opt",
    "seamforge-v03-opt": "seamforge-v03-opt",
    "seamforge-v03": "seamforge-v03-opt",
    "v03-opt": "seamforge-v03-opt",
    "ibm-bravyi": "ibm-bravyi",
    "ibm-bravyi-nature2024": "ibm-bravyi",
    "bravyi": "ibm-bravyi",
    "legacy-v15": "legacy-v15",
    "v15": "legacy-v15",
    "block": "block",
}


def resolve_depth7_schedule(schedule: Depth7Schedule | str) -> tuple[str, Depth7Schedule]:
    """Resolve a canonical schedule name, alias, or raw 4-tuple into ``(name, schedule)``."""
    if isinstance(schedule, str):
        key = schedule.strip().lower().replace("_", "-")
        canonical = _DEPTH7_SCHEDULE_ALIASES.get(key)
        if canonical is None:
            valid = ", ".join(sorted(DEPTH7_SCHEDULES))
            raise ValueError(f"Unknown depth-7 BB schedule {schedule!r}; expected one of: {valid}")
        return canonical, DEPTH7_SCHEDULES[canonical]

    norm = tuple(tuple(int(step) for step in blk) for blk in schedule)
    if len(norm) != 4 or any(len(blk) != 3 for blk in norm):
        raise ValueError("Depth-7 schedule must be a 4-tuple of 3-tuples (tX_A, tX_B, tZ_B, tZ_A).")
    sched_typed: Depth7Schedule = (
        (norm[0][0], norm[0][1], norm[0][2]),
        (norm[1][0], norm[1][1], norm[1][2]),
        (norm[2][0], norm[2][1], norm[2][2]),
        (norm[3][0], norm[3][1], norm[3][2]),
    )
    for name, reg_sched in DEPTH7_SCHEDULES.items():
        if sched_typed == reg_sched:
            return name, sched_typed
    return "custom", sched_typed


def verify_depth7_schedule(sched: Depth7Schedule | str) -> dict[str, Any]:
    """Algebraically verify depth-7 CNOT disjointness and CSS commutation."""
    sched_name, resolved = resolve_depth7_schedule(sched)
    t_xa, t_xb, t_zb, t_za = resolved
    x_rounds = set(t_xa) | set(t_xb)
    z_rounds = set(t_zb) | set(t_za)
    if len(t_xa) != 3 or len(t_xb) != 3 or len(t_zb) != 3 or len(t_za) != 3:
        raise ValueError("Each polynomial block must schedule exactly 3 CNOT layers.")
    if len(x_rounds) != 6 or not x_rounds.issubset(set(range(1, 8))):
        raise ValueError(f"X-ancilla rounds must be 6 distinct steps in 1..7, got {sorted(x_rounds)}")
    if len(z_rounds) != 6 or not z_rounds.issubset(set(range(1, 8))):
        raise ValueError(f"Z-ancilla rounds must be 6 distinct steps in 1..7, got {sorted(z_rounds)}")
    if set(t_xa) & set(t_zb):
        raise ValueError(f"L-register collision on rounds {sorted(set(t_xa) & set(t_zb))}")
    if set(t_xb) & set(t_za):
        raise ValueError(f"R-register collision on rounds {sorted(set(t_xb) & set(t_za))}")

    mismatches = []
    for p_idx in range(3):
        for q_idx in range(3):
            lhs = t_xa[p_idx] < t_zb[q_idx]
            rhs = t_xb[q_idx] < t_za[p_idx]
            if lhs != rhs:
                mismatches.append((p_idx, q_idx))
    if mismatches:
        raise ValueError(f"CSS commutation violated on (A_p, B_q) pairs: {mismatches}")

    return {
        "valid": True,
        "schedule_name": sched_name,
        "depth_cnot": 7,
        "t_x_a": list(t_xa),
        "t_x_b": list(t_xb),
        "t_z_bt": list(t_zb),
        "t_z_at": list(t_za),
        "x_idle_rounds": sorted(set(range(1, 8)) - x_rounds),
        "z_idle_rounds": sorted(set(range(1, 8)) - z_rounds),
        "pairwise_commutation_ok": True,
    }


def _monomial_perm_maps(
    code_name: str,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[list[int]]]:
    """Return permutation maps (row -> col) for A_i, A_i^T, B_i, B_i^T."""
    spec = BB_CODE_SPECS[code_name]
    l_dim = int(spec["l"])
    m_dim = int(spec["m"])
    s_l = _cyclic_shift_matrix(l_dim)
    s_m = _cyclic_shift_matrix(m_dim)
    i_l = np.eye(l_dim, dtype=np.uint8)
    i_m = np.eye(m_dim, dtype=np.uint8)
    x_mat = np.kron(s_l, i_m)
    y_mat = np.kron(i_l, s_m)

    def _term_mat(kind: str, power: int) -> np.ndarray:
        base = x_mat if kind == "x" else y_mat
        return (np.linalg.matrix_power(base, power) & 1).astype(np.uint8)

    def _perm_map(mat: np.ndarray) -> list[int]:
        return [int(np.argmax(mat[row])) for row in range(mat.shape[0])]

    a_mats = [_term_mat(k, pw) for k, pw in spec["a_terms"]]
    b_mats = [_term_mat(k, pw) for k, pw in spec["b_terms"]]
    return (
        [_perm_map(m) for m in a_mats],
        [_perm_map(m.T) for m in a_mats],
        [_perm_map(m) for m in b_mats],
        [_perm_map(m.T) for m in b_mats],
    )


def build_bb_memory_circuit(
    code_name: str,
    p: float,
    *,
    rounds: int | None = None,
    schedule: Depth7Schedule | str = DEFAULT_DEPTH7_SCHEDULE,
    basis: str = "Z",
) -> stim.Circuit:
    """Build exact depth-7 CNOT Stim circuit for IBM BB qLDPC Z-memory.

    Uniform circuit-level depolarizing noise p is applied to:
      - Every R (X_ERROR(p)) and RX (Z_ERROR(p)) reset
      - Every CX two-qubit gate (DEPOLARIZE2(p))
      - Every idle qubit in every CNOT round and ancilla reset/measurement layer (DEPOLARIZE1(p))
      - Every M (X_ERROR(p)) and MX (Z_ERROR(p)) measurement
    """
    if basis != "Z":
        raise ValueError(f"Only Z-memory basis is currently implemented, got {basis!r}")
    if p < 0.0 or p >= 0.5:
        raise ValueError(f"Noise probability p must be in [0, 0.5), got {p}")
    _, resolved_sched = resolve_depth7_schedule(schedule)
    verify_depth7_schedule(resolved_sched)

    code: BivariateBicycleCode = build_bb_code(code_name)
    r_count = int(code.d_claimed if rounds is None else rounds)
    if r_count < 1:
        raise ValueError(f"rounds must be >= 1, got {r_count}")

    lm = code.l_dim * code.m_dim
    l_q = list(range(lm))
    r_q = list(range(lm, 2 * lm))
    x_anc = list(range(2 * lm, 3 * lm))
    z_anc = list(range(3 * lm, 4 * lm))
    data_q = l_q + r_q
    all_q = list(range(4 * lm))

    a_map, at_map, b_map, bt_map = _monomial_perm_maps(code_name)
    t_xa, t_xb, t_zb, t_za = resolved_sched
    layer_ops: dict[int, list[tuple[str, int]]] = {step: [] for step in range(1, 8)}
    for idx, step in enumerate(t_xa):
        layer_ops[step].append(("XA", idx))
    for idx, step in enumerate(t_xb):
        layer_ops[step].append(("XB", idx))
    for idx, step in enumerate(t_zb):
        layer_ops[step].append(("ZB", idx))
    for idx, step in enumerate(t_za):
        layer_ops[step].append(("ZA", idx))

    noisy = p > 0.0
    circ = stim.Circuit()

    # Initialize all data qubits and Z-ancillas in |0>; X-ancillas are reset in |+> inside round 0.
    circ.append("R", all_q)
    if noisy:
        circ.append("X_ERROR", all_q, float(p))

    for t in range(r_count):
        # Ancilla preparation step (data qubits idle if noisy)
        circ.append("RX", x_anc)
        if noisy:
            circ.append("Z_ERROR", x_anc, float(p))
            if t == 0:
                circ.append("DEPOLARIZE1", data_q + z_anc, float(p))
        if t > 0:
            circ.append("R", z_anc)
            if noisy:
                circ.append("X_ERROR", z_anc, float(p))
                circ.append("DEPOLARIZE1", data_q, float(p))

        # 7 synchronized CNOT layers
        for step in range(1, 8):
            circ.append("TICK")
            pairs: list[int] = []
            busy: set[int] = set()
            for kind, idx in layer_ops[step]:
                for i in range(lm):
                    if kind == "XA":
                        ctrl, tgt = x_anc[i], l_q[a_map[idx][i]]
                    elif kind == "XB":
                        ctrl, tgt = x_anc[i], r_q[b_map[idx][i]]
                    elif kind == "ZB":
                        ctrl, tgt = l_q[bt_map[idx][i]], z_anc[i]
                    else:  # "ZA"
                        ctrl, tgt = r_q[at_map[idx][i]], z_anc[i]
                    pairs.append(ctrl)
                    pairs.append(tgt)
                    busy.add(ctrl)
                    busy.add(tgt)
            if len(pairs) != len(busy):
                raise RuntimeError(f"Qubit collision detected in CNOT layer {step}")
            circ.append("CX", pairs)
            if noisy:
                circ.append("DEPOLARIZE2", pairs, float(p))
                idle = [q for q in all_q if q not in busy]
                if idle:
                    circ.append("DEPOLARIZE1", idle, float(p))

        # Ancilla readout step (data qubits idle if noisy)
        circ.append("TICK")
        if noisy:
            circ.append("Z_ERROR", x_anc, float(p))
            circ.append("X_ERROR", z_anc, float(p))
            circ.append("DEPOLARIZE1", data_q, float(p))
        circ.append("MX", x_anc)
        circ.append("M", z_anc)

        # Measurement record order per round: X[0..lm-1], then Z[0..lm-1] (2*lm total).
        for i in range(lm):
            rec_z = -(lm - i)
            if t == 0:
                circ.append("DETECTOR", [stim.target_rec(rec_z)])
            else:
                circ.append("DETECTOR", [stim.target_rec(rec_z), stim.target_rec(rec_z - 2 * lm)])
        if t > 0:
            for i in range(lm):
                rec_x = -(2 * lm - i)
                circ.append("DETECTOR", [stim.target_rec(rec_x), stim.target_rec(rec_x - 2 * lm)])

    # Final Z-basis readout of all data qubits
    circ.append("TICK")
    if noisy:
        circ.append("X_ERROR", data_q, float(p))
    circ.append("M", data_q)

    # Final Z stabilizer parity checks comparing data readout against last Z-ancilla round
    for i in range(lm):
        supp = [int(q) for q in np.nonzero(code.H_Z[i])[0]]
        tgts = [stim.target_rec(-(2 * lm - q)) for q in supp]
        tgts.append(stim.target_rec(-(2 * lm + (lm - i))))
        circ.append("DETECTOR", tgts)

    # All 12 independent logical Z observables
    for li in range(code.k):
        supp = [int(q) for q in np.nonzero(code.L_Z[li])[0]]
        tgts = [stim.target_rec(-(2 * lm - q)) for q in supp]
        circ.append("OBSERVABLE_INCLUDE", tgts, li)

    return circ


@dataclass
class CompiledBBCircuitDEM:
    """Shared circuit-level DEM representation fed identically to all 4 QEC decoders."""

    code_name: str
    label: str
    rounds: int
    p: float
    sector: str
    num_qubits: int
    circuit: stim.Circuit
    detector_indices: np.ndarray
    full_num_detectors: int
    full_num_dem_errors: int
    n_det: int
    n_err: int
    n_obs: int
    dropped_zero_det_errors: int
    probs: np.ndarray
    prior_llr: np.ndarray
    obs_matrix: np.ndarray
    obs_mask: np.ndarray
    H_csc: csc_matrix
    c_ptr: np.ndarray
    c_idx: np.ndarray
    v_ptr: np.ndarray
    v_idx: np.ndarray
    edge_v: np.ndarray
    edge_c: np.ndarray
    v_cptr: np.ndarray
    v_checks: np.ndarray
    H_cols_bp: np.ndarray
    base_order: np.ndarray
    degree_histogram: dict[str, int]
    schedule_info: dict[str, Any]
    verification: dict[str, Any]


def z_sector_detector_indices(num_qubits: int, rounds: int) -> list[int]:
    """Return Z-check detector indices inside the full depth-7 BB Stim circuit."""
    lm = int(num_qubits) // 4
    z_dets = list(range(lm))
    pos = lm
    for _ in range(1, int(rounds)):
        z_dets.extend(range(pos, pos + lm))
        pos += 2 * lm
    z_dets.extend(range(pos, pos + lm))
    return z_dets


def verify_bb_circuit_noiseless(
    code_name: str,
    *,
    rounds: int | None = None,
    schedule: Depth7Schedule | str = DEFAULT_DEPTH7_SCHEDULE,
    noiseless_shots: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify exact GF(2) independence, noiseless DEM determinism, and 0 flips."""
    sched_name, resolved_sched = resolve_depth7_schedule(schedule)
    code = build_bb_code(code_name)
    r_count = int(code.d_claimed if rounds is None else rounds)
    hz_rank = int(code.rank_Z)
    stacked_rank = gf2_rank(np.concatenate([code.H_Z, code.L_Z], axis=0))
    hx_lz_nnz = int(np.sum((code.H_X @ code.L_Z.T) % 2))
    hx_hz_nnz = int(np.sum((code.H_X @ code.H_Z.T) % 2))
    if hx_hz_nnz != 0:
        raise RuntimeError(f"{code_name}: H_X @ H_Z.T != 0 (nnz={hx_hz_nnz})")
    if hx_lz_nnz != 0:
        raise RuntimeError(f"{code_name}: H_X @ L_Z.T != 0 (nnz={hx_lz_nnz})")
    if stacked_rank != hz_rank + code.k:
        raise RuntimeError(
            f"{code_name}: rank([H_Z; L_Z])={stacked_rank} != rank(H_Z)+{code.k}={hz_rank + code.k}"
        )

    c0 = build_bb_memory_circuit(code_name, 0.0, rounds=r_count, schedule=resolved_sched)
    # Raises ValueError immediately if any detector or observable is non-deterministic.
    dem0 = c0.detector_error_model()
    dets0, obs0 = c0.compile_detector_sampler(seed=int(seed)).sample(
        int(noiseless_shots), separate_observables=True
    )
    det_flips = int(np.sum(dets0))
    obs_flips = int(np.sum(obs0))
    if det_flips != 0 or obs_flips != 0:
        raise RuntimeError(
            f"{code_name}: noiseless simulation failed (det_flips={det_flips}, obs_flips={obs_flips})"
        )
    if int(c0.num_observables) != int(code.k):
        raise RuntimeError(f"{code_name}: expected {code.k} observables, got {c0.num_observables}")

    return {
        "code": code_name,
        "label": code.label,
        "schedule_name": sched_name,
        "rounds": r_count,
        "num_qubits": int(c0.num_qubits),
        "num_detectors": int(c0.num_detectors),
        "num_observables": int(c0.num_observables),
        "noiseless_dem_errors": int(dem0.num_errors),
        "noiseless_shots": int(noiseless_shots),
        "noiseless_detector_flips": det_flips,
        "noiseless_observable_flips": obs_flips,
        "hx_hz_comm_nnz": hx_hz_nnz,
        "hx_lz_nnz": hx_lz_nnz,
        "rank_hz": hz_rank,
        "rank_hz_stacked_lz": stacked_rank,
        "independent_logicals_ok": bool(stacked_rank == hz_rank + code.k),
        "deterministic_dem_ok": True,
    }


def compile_bb_circuit_dem(
    code_name: str,
    p: float,
    *,
    rounds: int | None = None,
    sector: str = "Z",
    schedule: Depth7Schedule | str = DEFAULT_DEPTH7_SCHEDULE,
    verify_noiseless: bool = True,
    noiseless_shots: int = 1000,
) -> CompiledBBCircuitDEM:
    """Compile exact circuit-level DEM matrices shared verbatim by all 4 QEC decoders.

    Parameters
    ----------
    sector : {"Z", "XZ"}
        "Z" extracts the exact CSS Z-check detector sector of the full depth-7
        CNOT X+Z circuit (Bravyi et al. Nature 2024 Z-memory decoding; preserves
        all circuit-level hook errors, measurement flips, resets, and idle noise
        while dropping X-check detectors that only correlate via Y errors).
        "XZ" retains every X and Z detector jointly.
    """
    if sector not in ("Z", "XZ"):
        raise ValueError(f"sector must be 'Z' or 'XZ', got {sector!r}")
    _, resolved_sched = resolve_depth7_schedule(schedule)
    code = build_bb_code(code_name)
    r_count = int(code.d_claimed if rounds is None else rounds)
    sched_info = verify_depth7_schedule(resolved_sched)
    verif = (
        verify_bb_circuit_noiseless(
            code_name, rounds=r_count, schedule=resolved_sched, noiseless_shots=noiseless_shots
        )
        if verify_noiseless
        else {}
    )

    circ = build_bb_memory_circuit(code_name, float(p), rounds=r_count, schedule=resolved_sched)
    dem_full = circ.detector_error_model(decompose_errors=False).flattened()
    full_n_det = int(circ.num_detectors)
    full_n_err = int(dem_full.num_errors)
    n_obs = int(circ.num_observables)
    if n_obs != code.k:
        raise RuntimeError(f"Expected {code.k} observables, got {n_obs}")

    if sector == "Z":
        det_idx_list = z_sector_detector_indices(int(circ.num_qubits), r_count)
        det_map = {d: i for i, d in enumerate(det_idx_list)}
        n_det = len(det_idx_list)
    else:
        det_idx_list = list(range(full_n_det))
        det_map = {d: d for d in det_idx_list}
        n_det = full_n_det

    merged: dict[tuple[frozenset[int], int], float] = {}
    dropped_zero_det = 0
    for inst in dem_full:
        if inst.type != "error":
            continue
        prob = float(inst.args_copy()[0])
        if prob <= 0.0:
            continue
        dets: set[int] = set()
        obs_m = 0
        for tgt in inst.targets_copy():
            if tgt.is_relative_detector_id():
                raw_id = int(tgt.val)
                vid = det_map.get(raw_id)
                if vid is not None:
                    if vid in dets:
                        dets.remove(vid)
                    else:
                        dets.add(vid)
            elif tgt.is_logical_observable_id():
                obs_m ^= 1 << int(tgt.val)
        if not dets:
            dropped_zero_det += 1
            continue
        ekey = (frozenset(dets), obs_m)
        if ekey in merged:
            p0 = merged[ekey]
            merged[ekey] = p0 * (1.0 - prob) + prob * (1.0 - p0)
        else:
            merged[ekey] = prob

    keys = list(merged.keys())
    n_err = len(keys)
    probs = np.clip(np.array([merged[k] for k in keys], dtype=np.float64), 1e-12, 0.5 - 1e-12)
    prior_llr = np.log((1.0 - probs) / probs).astype(np.float32)
    obs_mask = np.array([k[1] for k in keys], dtype=np.uint64)

    obs_matrix = np.zeros((n_obs, n_err), dtype=np.uint8)
    deg_counts: dict[int, int] = {}
    c_lists: list[list[int]] = [[] for _ in range(n_det)]
    v_lists: list[list[int]] = [[] for _ in range(n_err)]
    edge_v_list: list[int] = []
    edge_c_list: list[int] = []
    csc_rows: list[int] = []
    csc_cols: list[int] = []

    k_edge = 0
    for ei, (dets_fs, om) in enumerate(keys):
        deg = len(dets_fs)
        deg_counts[deg] = deg_counts.get(deg, 0) + 1
        for det_id in sorted(dets_fs):
            c_lists[det_id].append(k_edge)
            v_lists[ei].append(k_edge)
            edge_v_list.append(ei)
            edge_c_list.append(det_id)
            csc_rows.append(det_id)
            csc_cols.append(ei)
            k_edge += 1
        for li in range(n_obs):
            if (om >> li) & 1:
                obs_matrix[li, ei] = 1

    H_csc = csc_matrix(
        (np.ones(len(csc_rows), dtype=np.uint8), (csc_rows, csc_cols)),
        shape=(n_det, n_err),
        dtype=np.uint8,
    )

    c_ptr = np.zeros(n_det + 1, dtype=np.int32)
    c_idx = np.empty(k_edge, dtype=np.int32)
    pos = 0
    for c_id in range(n_det):
        for ek in c_lists[c_id]:
            c_idx[pos] = ek
            pos += 1
        c_ptr[c_id + 1] = pos

    v_ptr = np.zeros(n_err + 1, dtype=np.int32)
    v_idx = np.empty(k_edge, dtype=np.int32)
    v_cptr = np.zeros(n_err + 1, dtype=np.int32)
    v_checks = np.empty(k_edge, dtype=np.int32)
    pos = 0
    for v_id in range(n_err):
        for ek in v_lists[v_id]:
            v_idx[pos] = ek
            v_checks[pos] = edge_c_list[ek]
            pos += 1
        v_ptr[v_id + 1] = pos
        v_cptr[v_id + 1] = pos

    n_words = max(1, (n_det + 63) // 64)
    H_cols_bp = np.zeros((n_err, n_words), dtype=np.uint64)
    for ei, (dets_fs, _) in enumerate(keys):
        for det_id in dets_fs:
            H_cols_bp[ei, det_id >> 6] |= np.uint64(1) << np.uint64(det_id & 63)

    deg_hist = {str(dk): int(deg_counts[dk]) for dk in sorted(deg_counts)}

    return CompiledBBCircuitDEM(
        code_name=code_name,
        label=code.label,
        rounds=r_count,
        p=float(p),
        sector=sector,
        num_qubits=int(circ.num_qubits),
        circuit=circ,
        detector_indices=np.array(det_idx_list, dtype=np.int32),
        full_num_detectors=full_n_det,
        full_num_dem_errors=full_n_err,
        n_det=n_det,
        n_err=n_err,
        n_obs=n_obs,
        dropped_zero_det_errors=dropped_zero_det,
        probs=probs,
        prior_llr=prior_llr,
        obs_matrix=obs_matrix,
        obs_mask=obs_mask,
        H_csc=H_csc,
        c_ptr=c_ptr,
        c_idx=c_idx,
        v_ptr=v_ptr,
        v_idx=v_idx,
        edge_v=np.array(edge_v_list, dtype=np.int32),
        edge_c=np.array(edge_c_list, dtype=np.int32),
        v_cptr=v_cptr,
        v_checks=v_checks,
        H_cols_bp=H_cols_bp,
        base_order=np.arange(n_det, dtype=np.int32),
        degree_histogram=deg_hist,
        schedule_info=sched_info,
        verification=verif,
    )


def bits_to_u64_mask(bits: np.ndarray) -> np.ndarray:
    """Pack (n_shots, k) uint8 observable matrix into (n_shots,) uint64 bitmasks."""
    arr = np.asarray(bits, dtype=np.uint8) & 1
    shots, k = arr.shape
    mask = np.zeros(shots, dtype=np.uint64)
    for qi in range(k):
        mask |= arr[:, qi].astype(np.uint64) << np.uint64(qi)
    return mask


def run_live_bb_circuit_verification(
    code_name: str = "gross_144",
    p: float = 0.003,
    shots: int = 500,
    *,
    rounds: int | None = None,
    schedule: Depth7Schedule | str = DEFAULT_DEPTH7_SCHEDULE,
    seed: int = 20261222,
    n_threads: int = 8,
) -> dict[str, Any]:
    """Run live circuit-level depth-7 BB qLDPC verification using native C++17 PFv13-Fast."""
    from pinforge.native import cpp_available, relay_bp_ensemble_osd_v13_batch

    if not cpp_available():
        raise RuntimeError("Native C++17 cavity_core library is required for BB circuit decoding.")

    sched_name, resolved_sched = resolve_depth7_schedule(schedule)
    code = build_bb_code(code_name)
    r_count = int(code.d_claimed if rounds is None else rounds)
    dem = compile_bb_circuit_dem(
        code_name,
        float(p),
        rounds=r_count,
        sector="Z",
        schedule=resolved_sched,
        verify_noiseless=True,
        noiseless_shots=200,
    )
    dets_all, obs_all = dem.circuit.compile_detector_sampler(seed=int(seed)).sample(
        int(shots), separate_observables=True
    )
    dets_z = np.ascontiguousarray(dets_all[:, dem.detector_indices], dtype=np.uint8)
    true_m = bits_to_u64_mask(obs_all)

    t0 = time.perf_counter()
    pred_m, status, stats = relay_bp_ensemble_osd_v13_batch(
        dets_z,
        dem.n_det,
        dem.n_err,
        dem.prior_llr,
        dem.obs_mask,
        dem.c_ptr,
        dem.c_idx,
        dem.edge_v,
        dem.v_cptr,
        dem.v_checks,
        H_cols_bp=dem.H_cols_bp,
        max_rank=dem.n_det,
        base_order=dem.base_order,
        n_legs=24,
        leg0_iters=30,
        leg_iters=24,
        max_solutions=3,
        scale=1.0,
        damping=0.0,
        gamma0=0.10,
        gamma_low=-0.24,
        gamma_high=0.66,
        in_iter_mem=True,
        energy_gate=999.0,
        dirty_eps=0.05,
        llr_clip=30.0,
        use_osd_fallback=True,
        osd_cs_order=24,
        osd_cs_max_weight=4,
        osd_rank_mode=1,
        low_wt_thresh=0,
        conv0_extra_legs=6,
        seed=int(seed),
        n_threads=int(n_threads),
    )
    us_per_shot = float((time.perf_counter() - t0) * 1e6 / max(int(shots), 1))
    diff_m = true_m ^ pred_m
    n_err = int(np.sum(diff_m != 0))
    p_l = float(n_err / max(int(shots), 1))
    lo, hi = wilson_ci_95(n_err, int(shots))
    exact_syn_rate = float(np.mean(status > 0))
    bp_conv_rate = float(
        (stats["n_trivial"] + stats["n_leg0_conv"] + stats["n_relay_conv"]) / max(int(shots), 1)
    )
    return {
        "code": code_name,
        "label": code.label,
        "noise_model": "circuit",
        "sector": "Z",
        "schedule_name": sched_name,
        "schedule_info": dem.schedule_info,
        "rounds": r_count,
        "p": float(p),
        "shots": int(shots),
        "seed": int(seed),
        "n_det": dem.n_det,
        "n_err": dem.n_err,
        "n_obs": dem.n_obs,
        "noiseless_verification": dem.verification,
        "code_info": code.summary(),
        "pinforge_cavity_cpp": {
            "errors": n_err,
            "shots": int(shots),
            "block_error_rate": p_l,
            "wilson_95_ci": [lo, hi],
            "exact_syndrome_rate": exact_syn_rate,
            "bp_convergence_rate": bp_conv_rate,
            "osd_fallback_fraction": float(stats["n_osd_called"] / max(int(shots), 1)),
            "latency_us_per_shot": us_per_shot,
            "n_threads": int(n_threads),
            "backend": f"cpp17_v13_fast_{int(n_threads)}t",
            "diagnostics": stats,
        },
    }


__all__ = [
    "BLOCK_DEPTH7_SCHEDULE",
    "CompiledBBCircuitDEM",
    "DEFAULT_DEPTH7_SCHEDULE",
    "DEPTH7_SCHEDULES",
    "Depth7Schedule",
    "IBM_BRAVYI_NATURE2024_SCHEDULE",
    "LEGACY_V15_DEPTH7_SCHEDULE",
    "SEAMFORGE_V03_OPT_SCHEDULE",
    "bits_to_u64_mask",
    "build_bb_memory_circuit",
    "compile_bb_circuit_dem",
    "resolve_depth7_schedule",
    "run_live_bb_circuit_verification",
    "verify_bb_circuit_noiseless",
    "verify_depth7_schedule",
    "z_sector_detector_indices",
]
