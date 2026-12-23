"""IBM Quantum Bivariate Bicycle qLDPC Gross Codes mission for PinForge v1.1.0.

Constructs and cryptographically verifies the Bravyi et al. (Nature 2024, arXiv:2308.07915)
CSS Bivariate Bicycle qLDPC codes over F_2[x, y] / (x^l - 1, y^m - 1):
  - [[72, 12, 6]]:   l=6,  m=6, A = x^3 + y + y^2, B = y^3 + x + x^2
  - [[144, 12, 12]]: l=12, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2 ("Gross Code")

Both codes have weight-6 stabilizer checks and weight-3 qubit check-participation
degrees, so graph-based MWPM decoders (Google PyMatching) reject them with ValueError.
PinForge decodes them natively using the C++17 disordered-memory Relay-BP kernel fused
with native C++17 bitpacked uint64_t GF(2) OSD-0 / OSD-CS fallback across all k=12
logical qubits simultaneously via 64-bit observable masks.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymatching
from scipy.sparse import csc_matrix

from pinforge.missions.stim_qec import comparison_vs_baseline, wilson_ci_95
from pinforge.native import cpp_available, naive_bp_batch, relay_bp_batch

# Exact verified polynomial definitions from Bravyi et al., Nature 2024 (Table 1).
BB_CODE_SPECS: dict[str, dict[str, Any]] = {
    "bb_72": {
        "label": "[[72, 12, 6]]",
        "l": 6,
        "m": 6,
        "a_terms": (("x", 3), ("y", 1), ("y", 2)),
        "b_terms": (("y", 3), ("x", 1), ("x", 2)),
        "expected_n": 72,
        "expected_k": 12,
        "expected_d": 6,
    },
    "bb_90": {
        "label": "[[90, 8, 10]]",
        "l": 15,
        "m": 3,
        "a_terms": (("x", 9), ("y", 1), ("y", 2)),
        "b_terms": (("x", 0), ("x", 2), ("x", 7)),
        "expected_n": 90,
        "expected_k": 8,
        "expected_d": 10,
    },
    "bb_108": {
        "label": "[[108, 8, 10]]",
        "l": 9,
        "m": 6,
        "a_terms": (("x", 3), ("y", 1), ("y", 2)),
        "b_terms": (("y", 3), ("x", 1), ("x", 2)),
        "expected_n": 108,
        "expected_k": 8,
        "expected_d": 10,
    },
    "gross_144": {
        "label": "[[144, 12, 12]]",
        "l": 12,
        "m": 6,
        "a_terms": (("x", 3), ("y", 1), ("y", 2)),
        "b_terms": (("y", 3), ("x", 1), ("x", 2)),
        "expected_n": 144,
        "expected_k": 12,
        "expected_d": 12,
    },
    "two_gross_288": {
        "label": "[[288, 12, 18]]",
        "l": 12,
        "m": 12,
        "a_terms": (("x", 3), ("y", 2), ("y", 7)),
        "b_terms": (("y", 3), ("x", 1), ("x", 2)),
        "expected_n": 288,
        "expected_k": 12,
        "expected_d": 18,
    },
}


def _cyclic_shift_matrix(size: int) -> np.ndarray:
    mat = np.zeros((size, size), dtype=np.uint8)
    for i in range(size):
        mat[i, (i + 1) % size] = 1
    return mat


def _gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute reduced row echelon form over GF(2) and return (rref, pivot_cols)."""
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    rows, cols = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        rel = np.nonzero(A[r:, c])[0]
        if rel.size == 0:
            continue
        piv = r + int(rel[0])
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        # Eliminate column c in all other rows
        other = np.nonzero(A[:, c])[0]
        for i in other:
            if i != r:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


def gf2_rank(mat: np.ndarray) -> int:
    """Exact matrix rank over GF(2)."""
    _, pivots = _gf2_rref(mat)
    return len(pivots)


def _gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Exact basis for {v in F_2^n : mat @ v == 0 mod 2} as rows."""
    rref, pivots = _gf2_rref(mat)
    _, cols = rref.shape
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for fi, fc in enumerate(free_cols):
        basis[fi, fc] = 1
        for ri, pc in enumerate(pivots):
            if rref[ri, fc]:
                basis[fi, pc] = 1
    return basis


def _gf2_invert(mat: np.ndarray) -> np.ndarray:
    """Exact inverse of an invertible square matrix over GF(2)."""
    n = mat.shape[0]
    if mat.shape != (n, n):
        raise ValueError("Matrix must be square for GF(2) inversion")
    aug = np.concatenate([(mat & 1).astype(np.uint8), np.eye(n, dtype=np.uint8)], axis=1)
    rref, pivots = _gf2_rref(aug)
    if len(pivots) != n or any(p >= n for p in pivots):
        raise ValueError("Matrix is singular over GF(2)")
    return (rref[:, n:] & 1).astype(np.uint8)


def _quotient_basis(candidates: np.ndarray, mod_rows: np.ndarray) -> np.ndarray:
    """Extract independent basis of rowspace(candidates) modulo rowspace(mod_rows) over GF(2)."""
    rref_mod, piv_mod = _gf2_rref(mod_rows)
    n_mod = len(piv_mod)
    basis_mod = [(piv_mod[i], rref_mod[i].copy()) for i in range(n_mod)]
    extra_basis: list[tuple[int, np.ndarray]] = []
    kept: list[np.ndarray] = []

    for row in candidates:
        vec = (row & 1).copy()
        for pc, brow in basis_mod:
            if vec[pc]:
                vec ^= brow
        for pc, brow in extra_basis:
            if vec[pc]:
                vec ^= brow
        nz = np.nonzero(vec)[0]
        if nz.size == 0:
            continue
        first = int(nz[0])
        kept.append((row & 1).copy())
        # Insert into extra_basis in canonical form
        red = vec.copy()
        for pc, brow in extra_basis:
            if red[pc]:
                red ^= brow
        extra_basis.append((first, red))
    return np.array(kept, dtype=np.uint8)


def _compile_sector_graph(
    H: np.ndarray,
    L_obs: np.ndarray,
    probs: np.ndarray,
    exact_rank: int,
) -> dict[str, Any]:
    """Build CSR/CSC, bitpacked uint64 H columns, LLRs, and 64-bit observable masks."""
    H_u8 = (np.asarray(H, dtype=np.uint8) & 1)
    n_det, n_err = H_u8.shape
    k_obs = int(L_obs.shape[0])
    if k_obs > 64:
        raise ValueError(f"At most 64 logical observables supported per bitmask, got {k_obs}")

    probs_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 0.5 - 1e-12)
    prior_llr = np.log((1.0 - probs_clip) / probs_clip).astype(np.float32)

    obs_mask = np.zeros(n_err, dtype=np.uint64)
    for qi in range(k_obs):
        nz = np.nonzero(L_obs[qi] & 1)[0]
        bit = np.uint64(1) << np.uint64(qi)
        obs_mask[nz] |= bit

    c_lists: list[list[int]] = [[] for _ in range(n_det)]
    v_lists: list[list[int]] = [[] for _ in range(n_err)]
    edge_v_list: list[int] = []
    edge_c_list: list[int] = []
    k_edge = 0
    for v_id in range(n_err):
        checks = np.nonzero(H_u8[:, v_id])[0]
        for c_id in checks:
            c_i = int(c_id)
            c_lists[c_i].append(k_edge)
            v_lists[v_id].append(k_edge)
            edge_v_list.append(v_id)
            edge_c_list.append(c_i)
            k_edge += 1

    c_ptr = np.zeros(n_det + 1, dtype=np.int32)
    c_idx = np.empty(k_edge, dtype=np.int32)
    pos = 0
    for c_i in range(n_det):
        for ek in c_lists[c_i]:
            c_idx[pos] = ek
            pos += 1
        c_ptr[c_i + 1] = pos

    v_ptr = np.zeros(n_err + 1, dtype=np.int32)
    v_idx = np.empty(k_edge, dtype=np.int32)
    v_cptr = np.zeros(n_err + 1, dtype=np.int32)
    v_checks = np.empty(k_edge, dtype=np.int32)
    pos = 0
    for v_i in range(n_err):
        for ek in v_lists[v_i]:
            v_idx[pos] = ek
            v_checks[pos] = edge_c_list[ek]
            pos += 1
        v_ptr[v_i + 1] = pos
        v_cptr[v_i + 1] = pos

    n_words = max(1, (n_det + 63) // 64)
    H_cols_bp = np.zeros((n_err, n_words), dtype=np.uint64)
    for v_i in range(n_err):
        checks = np.nonzero(H_u8[:, v_i])[0]
        for c_id in checks:
            c_i = int(c_id)
            H_cols_bp[v_i, c_i >> 6] |= np.uint64(1) << np.uint64(c_i & 63)

    return {
        "n_det": int(n_det),
        "n_err": int(n_err),
        "n_obs": k_obs,
        "exact_rank": int(exact_rank),
        "prior_llr": prior_llr,
        "obs_mask": obs_mask,
        "c_ptr": c_ptr,
        "c_idx": c_idx,
        "v_ptr": v_ptr,
        "v_idx": v_idx,
        "edge_v": np.array(edge_v_list, dtype=np.int32),
        "edge_c": np.array(edge_c_list, dtype=np.int32),
        "v_cptr": v_cptr,
        "v_checks": v_checks,
        "H_cols_bp": H_cols_bp,
        "base_order": np.arange(n_det, dtype=np.int32),
        "H_u8": H_u8,
        "L_obs": (L_obs & 1).astype(np.uint8),
    }


@dataclass
class BivariateBicycleCode:
    """Verified CSS Bivariate Bicycle qLDPC code with exact logical basis."""

    name: str
    label: str
    l_dim: int
    m_dim: int
    n: int
    k: int
    d_claimed: int
    H_X: np.ndarray
    H_Z: np.ndarray
    L_X: np.ndarray
    L_Z: np.ndarray
    rank_X: int
    rank_Z: int
    row_weight: int
    col_weight: int
    pymatching_error: str

    def check_commutation_and_symplectic(self) -> dict[str, Any]:
        comm = int(np.sum((self.H_X @ self.H_Z.T) % 2))
        hx_lz = int(np.sum((self.H_X @ self.L_Z.T) % 2))
        hz_lx = int(np.sum((self.H_Z @ self.L_X.T) % 2))
        symp = (self.L_X @ self.L_Z.T) % 2
        symp_ok = bool(np.array_equal(symp, np.eye(self.k, dtype=np.uint8)))
        return {
            "hx_hz_comm_nnz": comm,
            "hx_lz_nnz": hx_lz,
            "hz_lx_nnz": hz_lx,
            "symplectic_identity_ok": symp_ok,
            "rank_X": self.rank_X,
            "rank_Z": self.rank_Z,
            "n_minus_ranks": self.n - self.rank_X - self.rank_Z,
            "k": self.k,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "n": self.n,
            "k": self.k,
            "d_published": self.d_claimed,
            "l": self.l_dim,
            "m": self.m_dim,
            "num_x_checks": int(self.H_X.shape[0]),
            "num_z_checks": int(self.H_Z.shape[0]),
            "rank_x": self.rank_X,
            "rank_z": self.rank_Z,
            "check_weight": self.row_weight,
            "qubit_degree": self.col_weight,
            "pymatching_supported": False,
            "pymatching_error": self.pymatching_error,
            "algebra_verified": self.check_commutation_and_symplectic(),
        }


_CODE_CACHE: dict[str, BivariateBicycleCode] = {}


def build_bb_code(code_name: str = "gross_144") -> BivariateBicycleCode:
    """Construct and algebraically verify an IBM Bivariate Bicycle qLDPC code."""
    if code_name in _CODE_CACHE:
        return _CODE_CACHE[code_name]
    if code_name not in BB_CODE_SPECS:
        raise ValueError(f"Unknown BB code {code_name!r}; expected one of {list(BB_CODE_SPECS)}")
    spec = BB_CODE_SPECS[code_name]
    l_dim = int(spec["l"])
    m_dim = int(spec["m"])
    S_l = _cyclic_shift_matrix(l_dim)
    S_m = _cyclic_shift_matrix(m_dim)
    I_l = np.eye(l_dim, dtype=np.uint8)
    I_m = np.eye(m_dim, dtype=np.uint8)
    x_mat = np.kron(S_l, I_m)
    y_mat = np.kron(I_l, S_m)

    def _eval_poly(terms: tuple[tuple[str, int], ...]) -> np.ndarray:
        acc = np.zeros((l_dim * m_dim, l_dim * m_dim), dtype=np.uint8)
        for kind, power in terms:
            base = x_mat if kind == "x" else y_mat
            acc ^= np.linalg.matrix_power(base, power) % 2
        return acc % 2

    A = _eval_poly(spec["a_terms"])
    B = _eval_poly(spec["b_terms"])
    H_X = (np.concatenate([A, B], axis=1) & 1).astype(np.uint8)
    H_Z = (np.concatenate([B.T, A.T], axis=1) & 1).astype(np.uint8)

    n = int(H_X.shape[1])
    if n != int(spec["expected_n"]):
        raise RuntimeError(f"Expected n={spec['expected_n']}, got {n}")
    if int(np.sum((H_X @ H_Z.T) % 2)) != 0:
        raise RuntimeError("CSS commutativity invariant H_X @ H_Z.T == 0 (mod 2) failed!")

    rank_X = gf2_rank(H_X)
    rank_Z = gf2_rank(H_Z)
    k = n - rank_X - rank_Z
    if k != int(spec["expected_k"]):
        raise RuntimeError(f"Expected k={spec['expected_k']}, got {k} (rank_X={rank_X}, rank_Z={rank_Z})")

    # Exact canonical symplectic logical basis: L_X in ker(H_Z)/row(H_X), L_Z in ker(H_X)/row(H_Z).
    L_X = _quotient_basis(_gf2_nullspace(H_Z), H_X)
    L_Z0 = _quotient_basis(_gf2_nullspace(H_X), H_Z)
    if L_X.shape != (k, n) or L_Z0.shape != (k, n):
        raise RuntimeError(f"Unexpected logical basis shapes: {L_X.shape}, {L_Z0.shape}")
    gram = (L_X @ L_Z0.T) % 2
    gram_inv = _gf2_invert(gram)
    L_Z = (gram_inv.T @ L_Z0) % 2

    assert int(np.sum((H_Z @ L_X.T) % 2)) == 0
    assert int(np.sum((H_X @ L_Z.T) % 2)) == 0
    assert np.array_equal((L_X @ L_Z.T) % 2, np.eye(k, dtype=np.uint8))

    row_w = int(H_X.sum(axis=1)[0])
    col_w = int(H_X.sum(axis=0)[0])
    assert bool(np.all(H_X.sum(axis=1) == row_w))
    assert bool(np.all(H_X.sum(axis=0) == col_w))

    pm_err = ""
    try:
        pymatching.Matching.from_check_matrix(csc_matrix(H_X))
    except Exception as exc:
        pm_err = f"{type(exc).__name__}: {exc}"
    else:  # pragma: no cover - defensive mathematical guard
        raise RuntimeError("PyMatching unexpectedly accepted weight-6 qLDPC matrix")

    code = BivariateBicycleCode(
        name=code_name,
        label=str(spec["label"]),
        l_dim=l_dim,
        m_dim=m_dim,
        n=n,
        k=k,
        d_claimed=int(spec["expected_d"]),
        H_X=H_X,
        H_Z=H_Z,
        L_X=L_X,
        L_Z=L_Z,
        rank_X=rank_X,
        rank_Z=rank_Z,
        row_weight=row_w,
        col_weight=col_w,
        pymatching_error=pm_err,
    )
    _CODE_CACHE[code_name] = code
    return code


def build_phenom_check_matrix(
    H_sector: np.ndarray,
    L_obs: np.ndarray,
    rounds: int,
    p_data_sector: float,
    p_meas: float,
    sector_rank: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Construct phenomenological multi-round space-time parity check matrix.

    Data errors e_t (t=0..R-1) trigger H_sector at detector block t and flip logicals L_obs.
    Measurement errors m_t (t=0..R-2) trigger identity edges at (t, c) and (t+1, c).
    Final round R-1 uses ideal transversal readout so every syndrome is in colspace(H_st).
    """
    m_c, n_q = H_sector.shape
    R = int(rounds)
    if R < 1:
        raise ValueError("rounds must be >= 1")
    n_det = R * m_c
    n_data = R * n_q
    n_meas = (R - 1) * m_c
    n_err = n_data + n_meas

    H_st = np.zeros((n_det, n_err), dtype=np.uint8)
    L_st = np.zeros((L_obs.shape[0], n_err), dtype=np.uint8)
    probs = np.empty(n_err, dtype=np.float64)

    for t in range(R):
        r0 = t * m_c
        c0 = t * n_q
        H_st[r0 : r0 + m_c, c0 : c0 + n_q] = H_sector
        L_st[:, c0 : c0 + n_q] = L_obs
        probs[c0 : c0 + n_q] = p_data_sector

    for t in range(R - 1):
        c0 = n_data + t * m_c
        r0 = t * m_c
        r1 = (t + 1) * m_c
        idx = np.arange(m_c)
        H_st[r0 + idx, c0 + idx] = 1
        H_st[r1 + idx, c0 + idx] = 1
        probs[c0 : c0 + m_c] = p_meas

    # Exact rank: first R-1 difference slices span full m_c via m_t; final sum adds sector_rank.
    st_rank = (R - 1) * m_c + int(sector_rank)
    return H_st, L_st, probs, st_rank


def _sample_depolarizing_code_capacity(
    code: BivariateBicycleCode,
    p: float,
    shots: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample true single-round depolarizing (I, X, Y, Z) errors and syndromes."""
    rng = np.random.default_rng(int(seed))
    u = rng.random((shots, code.n))
    p3 = float(p) / 3.0
    ex = (u < (2.0 * p3)).astype(np.uint8)            # X or Y
    ez = ((u >= p3) & (u < float(p))).astype(np.uint8)  # Y or Z
    syn_z = ((ex @ code.H_Z.T) & 1).astype(np.uint8)    # detects X errors
    syn_x = ((ez @ code.H_X.T) & 1).astype(np.uint8)    # detects Z errors
    obs_x_bits = ((ex @ code.L_Z.T) & 1).astype(np.uint8)
    obs_z_bits = ((ez @ code.L_X.T) & 1).astype(np.uint8)
    obs_x_mask = _bits_to_mask(obs_x_bits)
    obs_z_mask = _bits_to_mask(obs_z_bits)
    return syn_z, syn_x, obs_x_mask, obs_z_mask


def _sample_depolarizing_phenom(
    code: BivariateBicycleCode,
    p: float,
    rounds: int,
    shots: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample R-round phenomenological depolarizing noise with noisy syndrome measurements."""
    rng = np.random.default_rng(int(seed))
    R = int(rounds)
    m_x = int(code.H_X.shape[0])
    m_z = int(code.H_Z.shape[0])
    p3 = float(p) / 3.0

    # Cumulative data error parity at each round t
    ex_cum = np.zeros((shots, code.n), dtype=np.uint8)
    ez_cum = np.zeros((shots, code.n), dtype=np.uint8)
    det_z = np.zeros((shots, R * m_z), dtype=np.uint8)
    det_x = np.zeros((shots, R * m_x), dtype=np.uint8)
    prev_sz = np.zeros((shots, m_z), dtype=np.uint8)
    prev_sx = np.zeros((shots, m_x), dtype=np.uint8)

    for t in range(R):
        u = rng.random((shots, code.n))
        ex_t = (u < (2.0 * p3)).astype(np.uint8)
        ez_t = ((u >= p3) & (u < float(p))).astype(np.uint8)
        ex_cum ^= ex_t
        ez_cum ^= ez_t
        sz_t = ((ex_cum @ code.H_Z.T) & 1).astype(np.uint8)
        sx_t = ((ez_cum @ code.H_X.T) & 1).astype(np.uint8)
        if t < R - 1:
            sz_t ^= (rng.random((shots, m_z)) < float(p)).astype(np.uint8)
            sx_t ^= (rng.random((shots, m_x)) < float(p)).astype(np.uint8)
        det_z[:, t * m_z : (t + 1) * m_z] = sz_t ^ prev_sz
        det_x[:, t * m_x : (t + 1) * m_x] = sx_t ^ prev_sx
        prev_sz = sz_t
        prev_sx = sx_t

    obs_x_bits = ((ex_cum @ code.L_Z.T) & 1).astype(np.uint8)
    obs_z_bits = ((ez_cum @ code.L_X.T) & 1).astype(np.uint8)
    return det_z, det_x, _bits_to_mask(obs_x_bits), _bits_to_mask(obs_z_bits)


def _bits_to_mask(bits: np.ndarray) -> np.ndarray:
    shots, k = bits.shape
    mask = np.zeros(shots, dtype=np.uint64)
    for qi in range(k):
        mask |= bits[:, qi].astype(np.uint64) << np.uint64(qi)
    return mask


def _popcount_u64_array(arr: np.ndarray) -> np.ndarray:
    vals = np.asarray(arr, dtype=np.uint64)
    out = np.zeros(vals.shape, dtype=np.int32)
    tmp = vals.copy()
    while np.any(tmp):
        out += (tmp & np.uint64(1)).astype(np.int32)
        tmp >>= np.uint64(1)
    return out


def _block_and_qubit_stats(
    true_x: np.ndarray,
    true_z: np.ndarray,
    pred_x: np.ndarray,
    pred_z: np.ndarray,
    k: int,
    us_per_shot: float,
    conv_both: float | None = None,
    osd_frac: float | None = None,
) -> dict[str, Any]:
    diff_x = true_x ^ pred_x
    diff_z = true_z ^ pred_z
    any_err_mask = diff_x | diff_z
    block_err = any_err_mask != 0
    n_err = int(np.sum(block_err))
    shots = int(len(true_x))
    p_L = float(n_err / max(shots, 1))
    lo, hi = wilson_ci_95(n_err, shots)
    qubit_errs = int(np.sum(_popcount_u64_array(any_err_mask)))
    per_qubit_rate = float(qubit_errs / max(shots * k, 1))
    out: dict[str, Any] = {
        "errors": n_err,
        "shots": shots,
        "block_error_rate": p_L,
        "wilson_95_ci": [lo, hi],
        "per_logical_qubit_error_rate": per_qubit_rate,
        "x_sector_block_error_rate": float(np.mean(diff_x != 0)),
        "z_sector_block_error_rate": float(np.mean(diff_z != 0)),
        "latency_us_per_shot": float(us_per_shot),
    }
    if conv_both is not None:
        out["bp_convergence_rate"] = float(conv_both)
    if osd_frac is not None:
        out["osd_fallback_fraction"] = float(osd_frac)
    return out


def evaluate_bb_code_cell(
    code_name: str,
    p: float,
    shots: int,
    *,
    noise_model: str = "code_capacity",
    rounds: int = 6,
    seed: int = 20261222,
    naive_iters: int = 30,
    relay_params: dict[str, Any] | None = None,
    measure_single_thread: bool = True,
    single_thread_shots: int = 2000,
    n_threads: int = 8,
) -> dict[str, Any]:
    """Benchmark Uncorrected vs Naive BP vs PinForge-Cavity C++17 (Relay-BP + OSD-CS)."""
    if not cpp_available():
        raise RuntimeError("Native C++17 cavity_core library is required for IBM BB qLDPC decoding.")

    code = build_bb_code(code_name)
    r = 1 if noise_model == "code_capacity" else int(rounds)
    p_data_sec = 2.0 * float(p) / 3.0

    if noise_model == "code_capacity":
        g_z = _compile_sector_graph(
            code.H_Z, code.L_Z, np.full(code.n, p_data_sec, dtype=np.float64), code.rank_Z
        )
        g_x = _compile_sector_graph(
            code.H_X, code.L_X, np.full(code.n, p_data_sec, dtype=np.float64), code.rank_X
        )
        syn_z, syn_x, true_x, true_z = _sample_depolarizing_code_capacity(code, p, shots, seed)
        analytical_phys_block = float(1.0 - (1.0 - float(p)) ** code.n)
        default_params = {
            "n_legs": 16,
            "leg0_iters": 24,
            "leg_iters": 20,
            "max_solutions": 2,
            "scale": 0.80,
            "damping": 0.25,
            "gamma_low": -0.30,
            "gamma_high": 0.65,
            "energy_gate": 999.0,
            "dirty_eps": 0.05,
            "llr_clip": 30.0,
            "osd_cs_order": 16,
        }
    elif noise_model == "phenomenological":
        H_st_z, L_st_z, probs_z, rk_z = build_phenom_check_matrix(
            code.H_Z, code.L_Z, r, p_data_sec, float(p), code.rank_Z
        )
        H_st_x, L_st_x, probs_x, rk_x = build_phenom_check_matrix(
            code.H_X, code.L_X, r, p_data_sec, float(p), code.rank_X
        )
        g_z = _compile_sector_graph(H_st_z, L_st_z, probs_z, rk_z)
        g_x = _compile_sector_graph(H_st_x, L_st_x, probs_x, rk_x)
        syn_z, syn_x, true_x, true_z = _sample_depolarizing_phenom(code, p, r, shots, seed)
        analytical_phys_block = float(1.0 - (1.0 - float(p)) ** (r * code.n))
        default_params = {
            "n_legs": 12,
            "leg0_iters": 24,
            "leg_iters": 18,
            "max_solutions": 2,
            "scale": 0.80,
            "damping": 0.25,
            "gamma_low": -0.30,
            "gamma_high": 0.65,
            "energy_gate": 999.0,
            "dirty_eps": 0.08,
            "llr_clip": 30.0,
            "osd_cs_order": 12,
        }
    else:
        raise ValueError(f"Unknown noise_model {noise_model!r}")

    cfg = {**default_params, **(relay_params or {})}

    # 1. Uncorrected physical baseline
    zeros = np.zeros(shots, dtype=np.uint64)
    uncorr_stats = _block_and_qubit_stats(true_x, true_z, zeros, zeros, code.k, 0.0)
    uncorr_stats["analytical_physical_block_error_rate"] = analytical_phys_block

    # 2. Native C++17 Naive Undamped Flooding Min-Sum BP baseline (8-thread)
    t0 = time.perf_counter()
    nb_px, nb_cx = naive_bp_batch(
        syn_z, g_z["n_det"], g_z["n_err"], g_z["prior_llr"], g_z["obs_mask"],
        g_z["c_ptr"], g_z["c_idx"], g_z["v_ptr"], g_z["v_idx"], g_z["edge_v"],
        iters=naive_iters, llr_clip=float(cfg["llr_clip"]), n_threads=n_threads,
    )
    nb_pz, nb_cz = naive_bp_batch(
        syn_x, g_x["n_det"], g_x["n_err"], g_x["prior_llr"], g_x["obs_mask"],
        g_x["c_ptr"], g_x["c_idx"], g_x["v_ptr"], g_x["v_idx"], g_x["edge_v"],
        iters=naive_iters, llr_clip=float(cfg["llr_clip"]), n_threads=n_threads,
    )
    nb_us_8t = (time.perf_counter() - t0) * 1e6 / max(shots, 1)
    nb_conv = float(np.mean((nb_cx == 1) & (nb_cz == 1)))
    nb_stats = _block_and_qubit_stats(
        true_x, true_z, nb_px, nb_pz, code.k, nb_us_8t, conv_both=nb_conv
    )

    # 3. PinForge-Cavity C++17 (Relay-BP + native uint64 GF(2) OSD-CS, 8-thread)
    t1 = time.perf_counter()
    pf_px, pf_cx = relay_bp_batch(
        syn_z, g_z["n_det"], g_z["n_err"], g_z["prior_llr"], g_z["obs_mask"],
        g_z["c_ptr"], g_z["c_idx"], g_z["edge_v"], g_z["v_cptr"], g_z["v_checks"],
        H_cols_bp=g_z["H_cols_bp"], max_rank=g_z["exact_rank"],
        use_osd_fallback=True, base_order=g_z["base_order"],
        seed=int(seed) + 17, n_threads=n_threads, mode=0, **cfg,
    )
    pf_pz, pf_cz = relay_bp_batch(
        syn_x, g_x["n_det"], g_x["n_err"], g_x["prior_llr"], g_x["obs_mask"],
        g_x["c_ptr"], g_x["c_idx"], g_x["edge_v"], g_x["v_cptr"], g_x["v_checks"],
        H_cols_bp=g_x["H_cols_bp"], max_rank=g_x["exact_rank"],
        use_osd_fallback=True, base_order=g_x["base_order"],
        seed=int(seed) + 31, n_threads=n_threads, mode=0, **cfg,
    )
    pf_us_8t = (time.perf_counter() - t1) * 1e6 / max(shots, 1)
    pf_conv_both = float(np.mean((pf_cx == 1) & (pf_cz == 1)))
    pf_osd_any = float(np.mean((pf_cx == 0) | (pf_cz == 0)))
    pf_stats = _block_and_qubit_stats(
        true_x, true_z, pf_px, pf_pz, code.k, pf_us_8t,
        conv_both=pf_conv_both, osd_frac=pf_osd_any,
    )
    pf_stats["x_bp_convergence_rate"] = float(np.mean(pf_cx))
    pf_stats["z_bp_convergence_rate"] = float(np.mean(pf_cz))
    pf_stats["n_threads"] = n_threads
    pf_stats["backend"] = f"cpp17_{n_threads}t"

    # Optional 1-thread apples-to-apples latency measurement
    if measure_single_thread:
        st_n = min(shots, int(single_thread_shots))
        t_st_nb = time.perf_counter()
        naive_bp_batch(
            syn_z[:st_n], g_z["n_det"], g_z["n_err"], g_z["prior_llr"], g_z["obs_mask"],
            g_z["c_ptr"], g_z["c_idx"], g_z["v_ptr"], g_z["v_idx"], g_z["edge_v"],
            iters=naive_iters, llr_clip=float(cfg["llr_clip"]), n_threads=1,
        )
        naive_bp_batch(
            syn_x[:st_n], g_x["n_det"], g_x["n_err"], g_x["prior_llr"], g_x["obs_mask"],
            g_x["c_ptr"], g_x["c_idx"], g_x["v_ptr"], g_x["v_idx"], g_x["edge_v"],
            iters=naive_iters, llr_clip=float(cfg["llr_clip"]), n_threads=1,
        )
        nb_stats["latency_us_per_shot_1t"] = float((time.perf_counter() - t_st_nb) * 1e6 / max(st_n, 1))

        t_st_pf = time.perf_counter()
        relay_bp_batch(
            syn_z[:st_n], g_z["n_det"], g_z["n_err"], g_z["prior_llr"], g_z["obs_mask"],
            g_z["c_ptr"], g_z["c_idx"], g_z["edge_v"], g_z["v_cptr"], g_z["v_checks"],
            H_cols_bp=g_z["H_cols_bp"], max_rank=g_z["exact_rank"],
            use_osd_fallback=True, base_order=g_z["base_order"],
            seed=int(seed) + 17, n_threads=1, mode=0, **cfg,
        )
        relay_bp_batch(
            syn_x[:st_n], g_x["n_det"], g_x["n_err"], g_x["prior_llr"], g_x["obs_mask"],
            g_x["c_ptr"], g_x["c_idx"], g_x["edge_v"], g_x["v_cptr"], g_x["v_checks"],
            H_cols_bp=g_x["H_cols_bp"], max_rank=g_x["exact_rank"],
            use_osd_fallback=True, base_order=g_x["base_order"],
            seed=int(seed) + 31, n_threads=1, mode=0, **cfg,
        )
        pf_stats["latency_us_per_shot_1t"] = float((time.perf_counter() - t_st_pf) * 1e6 / max(st_n, 1))
        pf_stats["single_thread_shots"] = st_n

    # Paired McNemar on 12-logical-qubit block correctness
    true_ok = np.zeros(shots, dtype=np.uint8)
    uncorr_err = ((true_x | true_z) != 0).astype(np.uint8)
    nb_err = (((true_x ^ nb_px) | (true_z ^ nb_pz)) != 0).astype(np.uint8)
    pf_err = (((true_x ^ pf_px) | (true_z ^ pf_pz)) != 0).astype(np.uint8)

    vs_naive = comparison_vs_baseline(true_ok, nb_err, pf_err)
    vs_uncorr = comparison_vs_baseline(true_ok, uncorr_err, pf_err)

    return {
        "code": code_name,
        "label": code.label,
        "noise_model": noise_model,
        "rounds": r,
        "p": float(p),
        "shots": int(shots),
        "seed": int(seed),
        "n_det_per_sector": int(g_z["n_det"]),
        "n_err_per_sector": int(g_z["n_err"]),
        "exact_rank_per_sector": int(g_z["exact_rank"]),
        "params": cfg,
        "uncorrected": uncorr_stats,
        "naive_bp_cpp": nb_stats,
        "pinforge_cavity_cpp": pf_stats,
        "vs_naive_bp_cpp": vs_naive,
        "vs_uncorrected": vs_uncorr,
    }


def run_live_gross_code_comparison(
    code_name: str = "gross_144",
    p: float = 0.03,
    shots: int = 2000,
    seed: int = 20261222,
    *,
    noise_model: str = "code_capacity",
    rounds: int = 6,
) -> dict[str, Any]:
    """Fast live IBM Bivariate Bicycle qLDPC comparison for PinForge Studio v1.1.0."""
    code = build_bb_code(code_name)
    cell = evaluate_bb_code_cell(
        code_name,
        p=float(p),
        shots=int(shots),
        noise_model=noise_model,
        rounds=int(rounds),
        seed=int(seed),
        measure_single_thread=True,
        single_thread_shots=min(int(shots), 500),
    )
    return {
        "code_info": code.summary(),
        **cell,
    }


def format_code_capacity_summary(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize exact pseudo-threshold and win tallies across a BB qLDPC sweep."""
    wins_vs_naive = sum(
        1 for c in cells if c["vs_naive_bp_cpp"]["rel_ler_reduction_pct"] > 0.0
    )
    max_gain_vs_uncorr = max(
        (
            float(
                c["uncorrected"]["analytical_physical_block_error_rate"]
                / c["pinforge_cavity_cpp"]["block_error_rate"]
            )
            for c in cells
            if c["pinforge_cavity_cpp"]["block_error_rate"] > 0.0
        ),
        default=None,
    )
    min_supp_p = max(
        (
            float(c["p"])
            for c in cells
            if c["pinforge_cavity_cpp"]["block_error_rate"] < c["uncorrected"]["block_error_rate"]
        ),
        default=None,
    )
    return {
        "num_cells": len(cells),
        "wins_vs_naive_bp_cpp": wins_vs_naive,
        "max_block_error_suppression_vs_physical": max_gain_vs_uncorr,
        "max_tested_p_below_breakeven": min_supp_p,
        "total_shots": int(sum(c["shots"] for c in cells)),
        "mean_pinforge_us_8t": float(
            np.mean([c["pinforge_cavity_cpp"]["latency_us_per_shot"] for c in cells])
        ),
        "mean_pinforge_us_1t": float(
            np.mean(
                [
                    c["pinforge_cavity_cpp"].get("latency_us_per_shot_1t", math.nan)
                    for c in cells
                ]
            )
        ),
    }


__all__ = [
    "BB_CODE_SPECS",
    "BivariateBicycleCode",
    "build_bb_code",
    "build_phenom_check_matrix",
    "evaluate_bb_code_cell",
    "format_code_capacity_summary",
    "gf2_rank",
    "run_live_gross_code_comparison",
]
