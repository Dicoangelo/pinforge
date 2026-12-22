"""Auto-compiling ctypes wrapper for the native C++17 PinForge cavity decoder kernel."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

_SRC_PATH = Path(__file__).resolve().parent / "cavity_core.cpp"
_BUILD_LOCK = threading.Lock()
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None
_BUILD_ERROR: str | None = None


def _shared_lib_suffix() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if os.name == "nt":
        return ".dll"
    return ".so"


def _find_compiler() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        found = shutil.which(env_cxx)
        if found:
            return found
    for cand in ("clang++", "g++", "c++"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def _cache_dir() -> Path:
    override = os.environ.get("PINFORGE_NATIVE_CACHE_DIR")
    if override:
        p = Path(override)
        p.mkdir(parents=True, exist_ok=True)
        return p
    try:
        p = Path.home() / ".cache" / "pinforge" / "native"
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        p = Path(tempfile.gettempdir()) / "pinforge_native"
        p.mkdir(parents=True, exist_ok=True)
        return p


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int32
    c_u64 = ctypes.c_uint64
    c_f32 = ctypes.c_float
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    p_f32 = ctypes.POINTER(ctypes.c_float)

    lib.pinforge_abi_version.argtypes = []
    lib.pinforge_abi_version.restype = c_i32

    lib.osd0_batch.argtypes = [
        c_i32, p_u8, p_f32, c_i32, c_i32, c_i32,
        p_u64, p_f32, p_u64, c_i32, c_i32, c_i32,
        p_u64, p_u8,
    ]
    lib.osd0_batch.restype = c_i32

    lib.relay_bp_batch.argtypes = [
        c_i32, p_u8, p_u64, c_i32, c_i32,
        p_f32, p_u64, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_u64, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_f32, c_f32, c_f32, c_f32, c_f32, c_f32, c_f32,
        c_i32, c_i32, p_i32, c_u64, c_i32, c_i32,
        p_u64, p_u8,
    ]
    lib.relay_bp_batch.restype = c_i32

    lib.hybrid_corr_fastpath.argtypes = [
        c_i32, p_u8, p_u64, c_i32, c_i32,
        p_f32, p_u64, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_u64, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_f32, c_f32, c_f32, c_f32, c_f32, c_f32, c_f32,
        c_i32, c_i32, p_i32, c_u64, c_i32,
        p_u64, p_u8,
    ]
    lib.hybrid_corr_fastpath.restype = c_i32

    lib.naive_bp_batch.argtypes = [
        c_i32, p_u8, c_i32, c_i32,
        p_f32, p_u64, p_i32, p_i32, p_i32, p_i32, p_i32,
        c_i32, c_f32, c_i32,
        p_u64, p_u8,
    ]
    lib.naive_bp_batch.restype = c_i32

    p_i64 = ctypes.POINTER(ctypes.c_int64)
    lib.relay_bp_ensemble_osd_batch.argtypes = [
        c_i32, p_u8, p_u64, c_i32, c_i32,
        p_f32, p_u64, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_u64, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_f32, c_f32, c_f32, c_f32, c_f32, c_i32,
        c_f32, c_f32, c_f32,
        c_i32, c_i32, c_i32, c_i32, c_i32,
        p_i32, c_u64, c_i32,
        p_u64, p_u8, p_i64,
    ]
    lib.relay_bp_ensemble_osd_batch.restype = c_i32

    lib.relay_bp_ensemble_osd_v13_batch.argtypes = [
        c_i32, p_u8, p_u64, c_i32, c_i32,
        p_f32, p_u64, p_i32, p_i32, p_i32, p_i32, p_i32,
        p_u64, c_i32, c_i32,
        c_i32, c_i32, c_i32, c_i32,
        c_f32, c_f32, c_f32, c_f32, c_f32, c_i32,
        c_f32, c_f32, c_f32,
        c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        p_i32, c_u64, c_i32,
        p_u64, p_u8, p_i64,
    ]
    lib.relay_bp_ensemble_osd_v13_batch.restype = c_i32


def build_native(force: bool = False) -> Path | None:
    """Compile cavity_core.cpp into a cached shared library and return its path."""
    global _LIB_HANDLE, _LIB_PATH, _BUILD_ERROR
    with _BUILD_LOCK:
        if not force and _LIB_PATH is not None and _LIB_PATH.is_file():
            return _LIB_PATH
        if not _SRC_PATH.is_file():
            _BUILD_ERROR = f"Missing native source: {_SRC_PATH}"
            return None
        cxx = _find_compiler()
        if cxx is None:
            _BUILD_ERROR = "No C++17 compiler found (clang++, g++, c++)"
            return None

        src_bytes = _SRC_PATH.read_bytes()
        ver_proc = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=False)
        ver_lines = (ver_proc.stdout or ver_proc.stderr or "").splitlines()
        ver_str = ver_lines[0] if ver_proc.returncode == 0 and ver_lines else ""
        flags = ["-O3", "-std=c++17", "-fPIC", "-shared", "-Wall", "-Wextra"]
        if sys.platform != "darwin":
            flags.append("-pthread")
        key_raw = src_bytes + b"\n" + f"{cxx}|{ver_str}|{' '.join(flags)}".encode("utf-8")
        digest = hashlib.sha256(key_raw).hexdigest()[:16]
        out_path = _cache_dir() / f"cavity_core_{digest}{_shared_lib_suffix()}"

        if force or not out_path.is_file():
            fd, tmp_name = tempfile.mkstemp(
                dir=str(out_path.parent),
                prefix=".cavity_tmp_",
                suffix=_shared_lib_suffix(),
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = [cxx, *flags, str(_SRC_PATH), "-o", str(tmp_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    _BUILD_ERROR = f"C++ build failed ({proc.returncode}): {proc.stderr.strip()}"
                    tmp_path.unlink(missing_ok=True)
                    return None
                os.replace(tmp_path, out_path)
            except Exception as exc:
                tmp_path.unlink(missing_ok=True)
                _BUILD_ERROR = f"C++ build exception: {exc}"
                return None

        try:
            lib = ctypes.CDLL(str(out_path))
            _configure_signatures(lib)
            if int(lib.pinforge_abi_version()) != 110:
                _BUILD_ERROR = "Native library ABI version mismatch"
                return None
        except OSError as exc:
            _BUILD_ERROR = f"Failed to load native library: {exc}"
            return None

        _LIB_HANDLE = lib
        _LIB_PATH = out_path
        _BUILD_ERROR = None
        return out_path


def _get_lib() -> ctypes.CDLL:
    if _LIB_HANDLE is None:
        built = build_native(force=False)
        if built is None or _LIB_HANDLE is None:
            raise RuntimeError(_BUILD_ERROR or "Native C++17 cavity_core library unavailable.")
    return _LIB_HANDLE


def cpp_available() -> bool:
    """Return True if the native C++17 cavity_core library builds and loads."""
    if _LIB_HANDLE is not None:
        return True
    return build_native(force=False) is not None


def native_info() -> dict[str, object]:
    """Return compiler, shared library path, and availability metadata."""
    avail = cpp_available()
    cxx = _find_compiler()
    ver = None
    if cxx:
        proc = subprocess.run([cxx, "--version"], capture_output=True, text=True, check=False)
        lines = (proc.stdout or proc.stderr or "").splitlines()
        ver = lines[0].strip() if lines else None
    return {
        "available": avail,
        "compiler": cxx,
        "compiler_version": ver,
        "library_path": str(_LIB_PATH.name) if _LIB_PATH is not None else None,
        "abi_version": 110 if avail else None,
        "error": _BUILD_ERROR,
    }


def _ptr_u8(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint8):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _ptr_i32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _ptr_u64(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_uint64):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _ptr_f32(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def osd0_batch(
    dets_u8: np.ndarray,
    H_cols_bp: np.ndarray,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    *,
    soft_llrs: np.ndarray | None = None,
    max_rank: int | None = None,
    cs_order: int = 0,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run native C++17 bitpacked uint64_t GF(2) OSD-0 / OSD-CS on a batch of syndromes."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots, n_det = dets_c.shape
    H_c = np.ascontiguousarray(H_cols_bp, dtype=np.uint64)
    n_err, n_words = H_c.shape
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    soft_c = None if soft_llrs is None else np.ascontiguousarray(soft_llrs, dtype=np.float32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_ok = np.zeros(n_shots, dtype=np.uint8)
    rc = lib.osd0_batch(
        int(n_shots),
        _ptr_u8(dets_c),
        None if soft_c is None else _ptr_f32(soft_c),
        int(n_det),
        int(n_err),
        int(n_words),
        _ptr_u64(H_c),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        int(n_det if max_rank is None else max_rank),
        int(cs_order),
        int(n_threads),
        _ptr_u64(out_mask),
        _ptr_u8(out_ok),
    )
    if rc != 0:
        raise RuntimeError(f"native osd0_batch failed with code {rc}")
    return out_mask, out_ok


def relay_bp_batch(
    dets_u8: np.ndarray,
    n_det: int,
    n_err: int,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    c_ptr: np.ndarray,
    c_idx: np.ndarray,
    edge_v: np.ndarray,
    v_cptr: np.ndarray,
    v_checks: np.ndarray,
    *,
    fallback_mask: np.ndarray | None = None,
    H_cols_bp: np.ndarray | None = None,
    max_rank: int | None = None,
    n_legs: int = 20,
    leg0_iters: int = 20,
    leg_iters: int = 16,
    max_solutions: int = 3,
    scale: float = 0.88,
    damping: float = 0.20,
    gamma_low: float = -0.30,
    gamma_high: float = 0.75,
    energy_gate: float = 999.0,
    dirty_eps: float = 0.10,
    llr_clip: float = 30.0,
    use_osd_fallback: bool = False,
    osd_cs_order: int = 16,
    base_order: np.ndarray | None = None,
    seed: int = 2026,
    n_threads: int = 1,
    mode: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Run native C++17 dirty-bit damped Relay-BP (mode=0 exact parity, mode=1 turbo wavefront)."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots = int(dets_c.shape[0])
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    c_ptr_c = np.ascontiguousarray(c_ptr, dtype=np.int32)
    c_idx_c = np.ascontiguousarray(c_idx, dtype=np.int32)
    edge_v_c = np.ascontiguousarray(edge_v, dtype=np.int32)
    v_cptr_c = np.ascontiguousarray(v_cptr, dtype=np.int32)
    v_checks_c = np.ascontiguousarray(v_checks, dtype=np.int32)
    fb_c = None if fallback_mask is None else np.ascontiguousarray(fallback_mask, dtype=np.uint64)
    H_c = None if H_cols_bp is None else np.ascontiguousarray(H_cols_bp, dtype=np.uint64)
    n_words = int(H_c.shape[1]) if H_c is not None else max(1, (int(n_det) + 63) // 64)
    bo_c = None if base_order is None else np.ascontiguousarray(base_order, dtype=np.int32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_conv = np.zeros(n_shots, dtype=np.uint8)
    rc = lib.relay_bp_batch(
        n_shots,
        _ptr_u8(dets_c),
        None if fb_c is None else _ptr_u64(fb_c),
        int(n_det),
        int(n_err),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        _ptr_i32(c_ptr_c),
        _ptr_i32(c_idx_c),
        _ptr_i32(edge_v_c),
        _ptr_i32(v_cptr_c),
        _ptr_i32(v_checks_c),
        None if H_c is None else _ptr_u64(H_c),
        n_words,
        int(n_det if max_rank is None else max_rank),
        int(n_legs),
        int(leg0_iters),
        int(leg_iters),
        int(max_solutions),
        float(scale),
        float(damping),
        float(gamma_low),
        float(gamma_high),
        float(energy_gate),
        float(dirty_eps),
        float(llr_clip),
        1 if use_osd_fallback else 0,
        int(osd_cs_order),
        None if bo_c is None else _ptr_i32(bo_c),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        int(n_threads),
        int(mode),
        _ptr_u64(out_mask),
        _ptr_u8(out_conv),
    )
    if rc != 0:
        raise RuntimeError(f"native relay_bp_batch failed with code {rc}")
    return out_mask, out_conv


def hybrid_corr_fastpath(
    dets_u8: np.ndarray,
    n_det: int,
    n_err: int,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    c_ptr: np.ndarray,
    c_idx: np.ndarray,
    edge_v: np.ndarray,
    v_cptr: np.ndarray,
    v_checks: np.ndarray,
    *,
    fallback_mask: np.ndarray | None = None,
    H_cols_bp: np.ndarray | None = None,
    max_rank: int | None = None,
    fast_leg0_iters: int = 12,
    n_legs: int = 20,
    leg_iters: int = 16,
    max_solutions: int = 3,
    scale: float = 0.88,
    damping: float = 0.20,
    gamma_low: float = -0.30,
    gamma_high: float = 0.75,
    energy_gate: float = 999.0,
    dirty_eps: float = 0.10,
    llr_clip: float = 30.0,
    use_osd_fallback: bool = False,
    osd_cs_order: int = 16,
    base_order: np.ndarray | None = None,
    seed: int = 2026,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run native C++17 fast-path hybrid Relay-BP (fast Leg-0 wavefront + relay + OSD/fallback)."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots = int(dets_c.shape[0])
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    c_ptr_c = np.ascontiguousarray(c_ptr, dtype=np.int32)
    c_idx_c = np.ascontiguousarray(c_idx, dtype=np.int32)
    edge_v_c = np.ascontiguousarray(edge_v, dtype=np.int32)
    v_cptr_c = np.ascontiguousarray(v_cptr, dtype=np.int32)
    v_checks_c = np.ascontiguousarray(v_checks, dtype=np.int32)
    fb_c = None if fallback_mask is None else np.ascontiguousarray(fallback_mask, dtype=np.uint64)
    H_c = None if H_cols_bp is None else np.ascontiguousarray(H_cols_bp, dtype=np.uint64)
    n_words = int(H_c.shape[1]) if H_c is not None else max(1, (int(n_det) + 63) // 64)
    bo_c = None if base_order is None else np.ascontiguousarray(base_order, dtype=np.int32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_conv = np.zeros(n_shots, dtype=np.uint8)
    rc = lib.hybrid_corr_fastpath(
        n_shots,
        _ptr_u8(dets_c),
        None if fb_c is None else _ptr_u64(fb_c),
        int(n_det),
        int(n_err),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        _ptr_i32(c_ptr_c),
        _ptr_i32(c_idx_c),
        _ptr_i32(edge_v_c),
        _ptr_i32(v_cptr_c),
        _ptr_i32(v_checks_c),
        None if H_c is None else _ptr_u64(H_c),
        n_words,
        int(n_det if max_rank is None else max_rank),
        int(fast_leg0_iters),
        int(n_legs),
        int(leg_iters),
        int(max_solutions),
        float(scale),
        float(damping),
        float(gamma_low),
        float(gamma_high),
        float(energy_gate),
        float(dirty_eps),
        float(llr_clip),
        1 if use_osd_fallback else 0,
        int(osd_cs_order),
        None if bo_c is None else _ptr_i32(bo_c),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        int(n_threads),
        _ptr_u64(out_mask),
        _ptr_u8(out_conv),
    )
    if rc != 0:
        raise RuntimeError(f"native hybrid_corr_fastpath failed with code {rc}")
    return out_mask, out_conv


def naive_bp_batch(
    dets_u8: np.ndarray,
    n_det: int,
    n_err: int,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    c_ptr: np.ndarray,
    c_idx: np.ndarray,
    v_ptr: np.ndarray,
    v_idx: np.ndarray,
    edge_v: np.ndarray,
    *,
    iters: int = 20,
    llr_clip: float = 30.0,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run native C++17 undamped flooding min-sum BP baseline (scale=1.0, damping=0.0)."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots = int(dets_c.shape[0])
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    c_ptr_c = np.ascontiguousarray(c_ptr, dtype=np.int32)
    c_idx_c = np.ascontiguousarray(c_idx, dtype=np.int32)
    v_ptr_c = np.ascontiguousarray(v_ptr, dtype=np.int32)
    v_idx_c = np.ascontiguousarray(v_idx, dtype=np.int32)
    edge_v_c = np.ascontiguousarray(edge_v, dtype=np.int32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_conv = np.zeros(n_shots, dtype=np.uint8)
    rc = lib.naive_bp_batch(
        n_shots,
        _ptr_u8(dets_c),
        int(n_det),
        int(n_err),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        _ptr_i32(c_ptr_c),
        _ptr_i32(c_idx_c),
        _ptr_i32(v_ptr_c),
        _ptr_i32(v_idx_c),
        _ptr_i32(edge_v_c),
        int(iters),
        float(llr_clip),
        int(n_threads),
        _ptr_u64(out_mask),
        _ptr_u8(out_conv),
    )
    if rc != 0:
        raise RuntimeError(f"native naive_bp_batch failed with code {rc}")
    return out_mask, out_conv


def relay_bp_ensemble_osd_batch(
    dets_u8: np.ndarray,
    n_det: int,
    n_err: int,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    c_ptr: np.ndarray,
    c_idx: np.ndarray,
    edge_v: np.ndarray,
    v_cptr: np.ndarray,
    v_checks: np.ndarray,
    *,
    fallback_mask: np.ndarray | None = None,
    H_cols_bp: np.ndarray | None = None,
    max_rank: int | None = None,
    n_legs: int = 24,
    leg0_iters: int = 16,
    leg_iters: int = 24,
    max_solutions: int = 2,
    scale: float = 0.90,
    damping: float = 0.0,
    gamma0: float = 0.10,
    gamma_low: float = -0.24,
    gamma_high: float = 0.66,
    in_iter_mem: bool = True,
    energy_gate: float = 999.0,
    dirty_eps: float = 0.05,
    llr_clip: float = 30.0,
    use_osd_fallback: bool = True,
    osd_cs_order: int = 24,
    osd_cs_max_weight: int = 4,
    osd_rank_mode: int = 0,
    use_sparse_leg0: bool = False,
    base_order: np.ndarray | None = None,
    seed: int = 2026,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run PinForge-CavityOSD v1.2 (per-iter disordered memory Relay-BP + ensemble OSD-CS)."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots = int(dets_c.shape[0])
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    c_ptr_c = np.ascontiguousarray(c_ptr, dtype=np.int32)
    c_idx_c = np.ascontiguousarray(c_idx, dtype=np.int32)
    edge_v_c = np.ascontiguousarray(edge_v, dtype=np.int32)
    v_cptr_c = np.ascontiguousarray(v_cptr, dtype=np.int32)
    v_checks_c = np.ascontiguousarray(v_checks, dtype=np.int32)
    fb_c = None if fallback_mask is None else np.ascontiguousarray(fallback_mask, dtype=np.uint64)
    H_c = None if H_cols_bp is None else np.ascontiguousarray(H_cols_bp, dtype=np.uint64)
    n_words = int(H_c.shape[1]) if H_c is not None else max(1, (int(n_det) + 63) // 64)
    bo_c = None if base_order is None else np.ascontiguousarray(base_order, dtype=np.int32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_status = np.zeros(n_shots, dtype=np.uint8)
    out_stats = np.zeros(6, dtype=np.int64)
    rc = lib.relay_bp_ensemble_osd_batch(
        n_shots,
        _ptr_u8(dets_c),
        None if fb_c is None else _ptr_u64(fb_c),
        int(n_det),
        int(n_err),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        _ptr_i32(c_ptr_c),
        _ptr_i32(c_idx_c),
        _ptr_i32(edge_v_c),
        _ptr_i32(v_cptr_c),
        _ptr_i32(v_checks_c),
        None if H_c is None else _ptr_u64(H_c),
        n_words,
        int(n_det if max_rank is None else max_rank),
        int(n_legs),
        int(leg0_iters),
        int(leg_iters),
        int(max_solutions),
        float(scale),
        float(damping),
        float(gamma0),
        float(gamma_low),
        float(gamma_high),
        1 if in_iter_mem else 0,
        float(energy_gate),
        float(dirty_eps),
        float(llr_clip),
        1 if use_osd_fallback else 0,
        int(osd_cs_order),
        int(osd_cs_max_weight),
        int(osd_rank_mode),
        1 if use_sparse_leg0 else 0,
        None if bo_c is None else _ptr_i32(bo_c),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        int(n_threads),
        _ptr_u64(out_mask),
        _ptr_u8(out_status),
        out_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise RuntimeError(f"native relay_bp_ensemble_osd_batch failed with code {rc}")
    stats = {
        "n_trivial": int(out_stats[0]),
        "n_leg0_conv": int(out_stats[1]),
        "n_relay_conv": int(out_stats[2]),
        "n_osd_called": int(out_stats[3]),
        "n_osd_solved": int(out_stats[4]),
        "total_legs_run": int(out_stats[5]),
    }
    return out_mask, out_status, stats


def relay_bp_ensemble_osd_v13_batch(
    dets_u8: np.ndarray,
    n_det: int,
    n_err: int,
    prior_llr: np.ndarray,
    obs_mask: np.ndarray,
    c_ptr: np.ndarray,
    c_idx: np.ndarray,
    edge_v: np.ndarray,
    v_cptr: np.ndarray,
    v_checks: np.ndarray,
    *,
    fallback_mask: np.ndarray | None = None,
    H_cols_bp: np.ndarray | None = None,
    max_rank: int | None = None,
    n_legs: int = 60,
    leg0_iters: int = 40,
    leg_iters: int = 32,
    max_solutions: int = 5,
    scale: float = 1.0,
    damping: float = 0.0,
    gamma0: float = 0.10,
    gamma_low: float = -0.24,
    gamma_high: float = 0.66,
    in_iter_mem: bool = True,
    energy_gate: float = 999.0,
    dirty_eps: float = 0.05,
    llr_clip: float = 30.0,
    use_osd_fallback: bool = True,
    osd_cs_order: int = 40,
    osd_cs_max_weight: int = 4,
    osd_rank_mode: int = 1,
    use_sparse_leg0: bool = False,
    low_wt_thresh: int = 0,
    conv0_extra_legs: int = 6,
    base_order: np.ndarray | None = None,
    seed: int = 2026,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run PinForge-CavityOSD v1.3 (adaptive HQ, sparse mem queue, branchless min-sum)."""
    lib = _get_lib()
    dets_c = np.ascontiguousarray(dets_u8, dtype=np.uint8)
    n_shots = int(dets_c.shape[0])
    prior_c = np.ascontiguousarray(prior_llr, dtype=np.float32)
    obs_c = np.ascontiguousarray(obs_mask, dtype=np.uint64)
    c_ptr_c = np.ascontiguousarray(c_ptr, dtype=np.int32)
    c_idx_c = np.ascontiguousarray(c_idx, dtype=np.int32)
    edge_v_c = np.ascontiguousarray(edge_v, dtype=np.int32)
    v_cptr_c = np.ascontiguousarray(v_cptr, dtype=np.int32)
    v_checks_c = np.ascontiguousarray(v_checks, dtype=np.int32)
    fb_c = None if fallback_mask is None else np.ascontiguousarray(fallback_mask, dtype=np.uint64)
    H_c = None if H_cols_bp is None else np.ascontiguousarray(H_cols_bp, dtype=np.uint64)
    n_words = int(H_c.shape[1]) if H_c is not None else max(1, (int(n_det) + 63) // 64)
    bo_c = None if base_order is None else np.ascontiguousarray(base_order, dtype=np.int32)

    out_mask = np.zeros(n_shots, dtype=np.uint64)
    out_status = np.zeros(n_shots, dtype=np.uint8)
    out_stats = np.zeros(7, dtype=np.int64)
    rc = lib.relay_bp_ensemble_osd_v13_batch(
        n_shots,
        _ptr_u8(dets_c),
        None if fb_c is None else _ptr_u64(fb_c),
        int(n_det),
        int(n_err),
        _ptr_f32(prior_c),
        _ptr_u64(obs_c),
        _ptr_i32(c_ptr_c),
        _ptr_i32(c_idx_c),
        _ptr_i32(edge_v_c),
        _ptr_i32(v_cptr_c),
        _ptr_i32(v_checks_c),
        None if H_c is None else _ptr_u64(H_c),
        n_words,
        int(n_det if max_rank is None else max_rank),
        int(n_legs),
        int(leg0_iters),
        int(leg_iters),
        int(max_solutions),
        float(scale),
        float(damping),
        float(gamma0),
        float(gamma_low),
        float(gamma_high),
        1 if in_iter_mem else 0,
        float(energy_gate),
        float(dirty_eps),
        float(llr_clip),
        1 if use_osd_fallback else 0,
        int(osd_cs_order),
        int(osd_cs_max_weight),
        int(osd_rank_mode),
        1 if use_sparse_leg0 else 0,
        int(low_wt_thresh),
        int(conv0_extra_legs),
        None if bo_c is None else _ptr_i32(bo_c),
        int(seed) & 0xFFFFFFFFFFFFFFFF,
        int(n_threads),
        _ptr_u64(out_mask),
        _ptr_u8(out_status),
        out_stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rc != 0:
        raise RuntimeError(f"native relay_bp_ensemble_osd_v13_batch failed with code {rc}")
    stats = {
        "n_trivial": int(out_stats[0]),
        "n_leg0_conv": int(out_stats[1]),
        "n_relay_conv": int(out_stats[2]),
        "n_osd_called": int(out_stats[3]),
        "n_osd_solved": int(out_stats[4]),
        "total_legs_run": int(out_stats[5]),
        "n_fast_exits": int(out_stats[6]),
    }
    return out_mask, out_status, stats


__all__ = [
    "build_native",
    "cpp_available",
    "hybrid_corr_fastpath",
    "naive_bp_batch",
    "native_info",
    "osd0_batch",
    "relay_bp_batch",
    "relay_bp_ensemble_osd_batch",
    "relay_bp_ensemble_osd_v13_batch",
]
