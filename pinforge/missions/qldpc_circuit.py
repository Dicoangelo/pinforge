"""Exact Bravyi et al. (Nature 2024, arXiv:2308.07915) full circuit-level Stim circuits.

Constructs depth-7 CNOT syndrome-extraction circuits with uniform circuit-level
depolarizing noise for IBM Bivariate Bicycle qLDPC codes:
  - [[72, 12, 6]]   (l=6,  m=6,  144 physical qubits, R=6 rounds)
  - [[144, 12, 12]] (l=12, m=6,  288 physical qubits, R=12 rounds, "Gross Code")

Both circuits preserve exact pairwise CSS commutation across all 9 (A_p, B_q)
monomial intersections at every round, yield 0 non-deterministic detectors in
noiseless `circuit.detector_error_model()`, and encode all k=12 independent
logical Z observables verified over GF(2):
  - H_X @ H_Z.T == 0 (mod 2)
  - H_X @ L_Z.T == 0 (mod 2)
  - rank([H_Z; L_Z]) == rank(H_Z) + 12 (mod 2)
"""

from __future__ import annotations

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

# Depth-7 CNOT schedule (tX_A, tX_B, tZ_B, tZ_A):
#   - X-ancillas act in rounds {2..7} on L (A_1, A_2, A_3) and R (B_1, B_2, B_3), idle round 1.
#   - Z-ancillas act in rounds {1..6} on L (B_1^T, B_2^T, B_3^T) and R (A_1^T, A_2^T, A_3^T), idle round 7.
#   - Exact cancellation condition: (tX_A[p] < tZ_B[q]) == (tX_B[q] < tZ_A[p]) for all p, q in {0, 1, 2}.
#   - Zero qubit collisions in every CNOT round 1..7; max DEM hyperedge degree is 8.
DEFAULT_DEPTH7_SCHEDULE: tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
] = (
    (2, 4, 6),  # X-check -> L via A_1, A_2, A_3
    (3, 5, 7),  # X-check -> R via B_1, B_2, B_3
    (5, 3, 1),  # L -> Z-check via B_1^T, B_2^T, B_3^T
    (6, 4, 2),  # R -> Z-check via A_1^T, A_2^T, A_3^T
)

# Alternate block-interleaved depth-7 schedule kept for reference / ablation.
BLOCK_DEPTH7_SCHEDULE: tuple[
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
    tuple[int, int, int],
] = (
    (2, 6, 7),
    (3, 4, 5),
    (3, 4, 5),
    (6, 1, 2),
)


def verify_depth7_schedule(
    sched: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ]
) -> dict[str, Any]:
    """Algebraically verify depth-7 CNOT disjointness and CSS commutation."""
    t_xa, t_xb, t_zb, t_za = sched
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
    schedule: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ] = DEFAULT_DEPTH7_SCHEDULE,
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
    verify_depth7_schedule(schedule)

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
    t_xa, t_xb, t_zb, t_za = schedule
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
    schedule: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ] = DEFAULT_DEPTH7_SCHEDULE,
    noiseless_shots: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify exact GF(2) independence, noiseless DEM determinism, and 0 flips."""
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

    c0 = build_bb_memory_circuit(code_name, 0.0, rounds=r_count, schedule=schedule)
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
    schedule: tuple[
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
        tuple[int, int, int],
    ] = DEFAULT_DEPTH7_SCHEDULE,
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
    code = build_bb_code(code_name)
    r_count = int(code.d_claimed if rounds is None else rounds)
    sched_info = verify_depth7_schedule(schedule)
    verif = (
        verify_bb_circuit_noiseless(
            code_name, rounds=r_count, schedule=schedule, noiseless_shots=noiseless_shots
        )
        if verify_noiseless
        else {}
    )

    circ = build_bb_memory_circuit(code_name, float(p), rounds=r_count, schedule=schedule)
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


__all__ = [
    "BLOCK_DEPTH7_SCHEDULE",
    "CompiledBBCircuitDEM",
    "DEFAULT_DEPTH7_SCHEDULE",
    "bits_to_u64_mask",
    "build_bb_memory_circuit",
    "compile_bb_circuit_dem",
    "verify_bb_circuit_noiseless",
    "verify_depth7_schedule",
]
