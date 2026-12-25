"""Pure-stdlib live HTTP/JSON API server for PinForge Studio v1.6.0."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pinforge import __version__
from pinforge.cli import (
    _probe_environment,
    build_interactive_mission,
    run_qec_head_to_head,
)
from pinforge.compiler import PinForgeCompiler
from pinforge.crypto import verify_ledger_report

_MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB hard cap
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_BENCHMARKS_DIR = Path(__file__).resolve().parent.parent / "benchmarks"
_PAPERS_DIR = Path(__file__).resolve().parent.parent / "papers"
_ALLOWED_PAPERS = frozenset({"pinforge_qec_sota.pdf", "pinforge_kvcache_sota.pdf"})
_COMPUTE_LOCK = threading.Lock()
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE: dict[int, Any] = {}

_ALLOWED_QEC_TASKS = frozenset(
    {
        "surface_code:rotated_memory_x",
        "surface_code:rotated_memory_z",
        "color_code:memory_xyz",
    }
)


def _strip_local_paths(obj: Any) -> Any:
    """Recursively redact accidental local home-directory paths from outbound JSON."""
    if isinstance(obj, dict):
        return {k: _strip_local_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_local_paths(x) for x in obj]
    if isinstance(obj, str) and ("/Users/" in obj or "/home/" in obj):
        return Path(obj).name
    return obj


def _load_sealed_benchmark(filename: str) -> dict[str, Any] | None:
    path = _BENCHMARKS_DIR / filename
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    verification = verify_ledger_report(raw)
    return {
        "available": True,
        "verification": verification,
        "report": _strip_local_paths(raw),
    }


def _health_payload() -> dict[str, Any]:
    env = _probe_environment()
    qec_sota_ok = (_BENCHMARKS_DIR / "qec_sota_v12_results.json").is_file()
    kv_sota_ok = (_BENCHMARKS_DIR / "kv_sota_v12_results.json").is_file()
    qec_v13_ok = (_BENCHMARKS_DIR / "qec_v13_sota_results.json").is_file()
    qec_v14_ok = (_BENCHMARKS_DIR / "qec_v14_prestige_results.json").is_file()
    qec_v15_ok = (_BENCHMARKS_DIR / "qec_v15_two_gross_results.json").is_file()
    kv_v13_ok = (_BENCHMARKS_DIR / "kv_v13_gpu_results.json").is_file()
    kv_7b_ok = (_BENCHMARKS_DIR / "kv_v13_7b_colab_results.json").is_file()
    kv_a100_ok = (_BENCHMARKS_DIR / "kv_v15_7b_bf16_a100_results.json").is_file()
    papers_ok = all((_PAPERS_DIR / name).is_file() for name in _ALLOWED_PAPERS)
    env["qec_sota_ready"] = qec_sota_ok
    env["kv_sota_ready"] = kv_sota_ok
    env["qec_v13_ready"] = qec_v13_ok
    env["qec_v14_prestige_ready"] = qec_v14_ok
    env["qec_v15_two_gross_ready"] = qec_v15_ok
    env["kv_gpu_results_ready"] = kv_v13_ok
    env["kv_7b_colab_ready"] = kv_7b_ok
    env["kv_7b_bf16_a100_ready"] = kv_a100_ok
    env["papers_ready"] = papers_ok
    env["sealed_benchmarks_available"] = {
        "stim_qec": (_BENCHMARKS_DIR / "stim_qec_results.json").is_file(),
        "vector_quant": (_BENCHMARKS_DIR / "vector_quant_results.json").is_file(),
        "qec_v11_turbo": (_BENCHMARKS_DIR / "qec_v11_turbo_results.json").is_file(),
        "qwen_kvcache": (_BENCHMARKS_DIR / "qwen_kvcache_results.json").is_file(),
        "qec_sota_v12": qec_sota_ok,
        "kv_sota_v12": kv_sota_ok,
        "qec_v13_sota": qec_v13_ok,
        "qec_v14_prestige": qec_v14_ok,
        "qec_v15_two_gross": qec_v15_ok,
        "kv_v13_gpu": kv_v13_ok,
        "kv_v13_7b_colab": kv_7b_ok,
        "kv_v15_7b_bf16_a100": kv_a100_ok,
    }
    return env


def _sealed_results_payload() -> dict[str, Any]:
    qec = _load_sealed_benchmark("stim_qec_results.json")
    vq = _load_sealed_benchmark("vector_quant_results.json")
    qec_v11 = _load_sealed_benchmark("qec_v11_turbo_results.json")
    qwen_kv = _load_sealed_benchmark("qwen_kvcache_results.json")
    qec_sota = _load_sealed_benchmark("qec_sota_v12_results.json")
    kv_sota = _load_sealed_benchmark("kv_sota_v12_results.json")
    qec_v13 = _load_sealed_benchmark("qec_v13_sota_results.json")
    qec_v14 = _load_sealed_benchmark("qec_v14_prestige_results.json")
    qec_v15 = _load_sealed_benchmark("qec_v15_two_gross_results.json")
    kv_v13 = _load_sealed_benchmark("kv_v13_gpu_results.json")
    kv_7b = _load_sealed_benchmark("kv_v13_7b_colab_results.json")
    kv_a100 = _load_sealed_benchmark("kv_v15_7b_bf16_a100_results.json")
    return {
        "version": __version__,
        "stim_qec": qec if qec is not None else {"available": False},
        "vector_quant": vq if vq is not None else {"available": False},
        "qec_v11_turbo": qec_v11 if qec_v11 is not None else {"available": False},
        "qwen_kvcache": qwen_kv if qwen_kv is not None else {"available": False},
        "qec_sota_v12": qec_sota if qec_sota is not None else {"available": False},
        "kv_sota_v12": kv_sota if kv_sota is not None else {"available": False},
        "qec_v13_sota": qec_v13 if qec_v13 is not None else {"available": False},
        "qec_v14_prestige": qec_v14 if qec_v14 is not None else {"available": False},
        "qec_v15_two_gross": qec_v15 if qec_v15 is not None else {"available": False},
        "kv_v13_gpu": kv_v13 if kv_v13 is not None else {"available": False},
        "kv_v13_7b_colab": kv_7b if kv_7b is not None else {"available": False},
        "kv_v15_7b_bf16_a100": kv_a100 if kv_a100 is not None else {"available": False},
    }


def _get_cached_index(ratio: int) -> Any | None:
    """Lazy-load and cache CompressedVectorIndex once per ratio."""
    from pinforge.live_index import CompressedVectorIndex, default_index_path

    if ratio in _INDEX_CACHE:
        return _INDEX_CACHE[ratio]
    idx_path = default_index_path(ratio)
    if not idx_path.is_file():
        return None
    idx = CompressedVectorIndex.load(idx_path, ratio=ratio)
    _INDEX_CACHE[ratio] = idx
    return idx


def _parse_int(body: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    raw = body.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be an integer")
    val = int(raw)
    return max(lo, min(hi, val))


def _parse_float(body: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    raw = body.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{key} must be a number")
    val = float(raw)
    if not (lo <= val <= hi):
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return val


class _PinForgeRequestHandler(BaseHTTPRequestHandler):
    server_version = f"PinForgeStudio/{__version__}"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        status: int,
        payload: bytes,
        content_type: str,
        *,
        no_store: bool = True,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status: int, data: dict[str, Any]) -> None:
        encoded = json.dumps(_strip_local_paths(data), allow_nan=False).encode("utf-8")
        self._send_bytes(status, encoded, "application/json; charset=utf-8", no_store=True)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("invalid Content-Length header") from exc
        if length < 0:
            raise ValueError("negative Content-Length")
        if length > _MAX_BODY_BYTES:
            raise OverflowError("request body exceeds 10 MB limit")
        if length == 0:
            return {}
        body_bytes = self.rfile.read(length)
        if len(body_bytes) != length:
            raise ValueError("incomplete request body")
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        if route in ("/", "/index.html"):
            index_path = _STATIC_DIR / "index.html"
            if not index_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "studio frontend not found"})
                return
            self._send_bytes(
                HTTPStatus.OK,
                index_path.read_bytes(),
                "text/html; charset=utf-8",
                no_store=False,
            )
            return
        if route == "/api/health":
            self._send_json(HTTPStatus.OK, _health_payload())
            return
        if route == "/api/sealed-results":
            self._send_json(HTTPStatus.OK, _sealed_results_payload())
            return
        if route.startswith("/papers/"):
            name = route[len("/papers/"):]
            if name not in _ALLOWED_PAPERS:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "paper pdf not found"})
                return
            pdf_path = _PAPERS_DIR / name
            if not pdf_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "paper pdf not yet compiled"})
                return
            pdf_bytes = pdf_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", f'inline; filename="{name}"')
            self.send_header("Content-Length", str(len(pdf_bytes)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(pdf_bytes)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except OverflowError:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "body exceeds 10 MB limit"})
            return
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON request body"})
            return

        if route == "/api/verify-ledger":
            report = body.get("report")
            if not isinstance(report, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing object field 'report'"})
                return
            res = verify_ledger_report(report)
            self._send_json(HTTPStatus.OK, res)
            return

        if route == "/api/qec-live":
            try:
                distance = _parse_int(body, "distance", 5, 3, 9)
                if distance not in (3, 5, 7, 9):
                    raise ValueError("distance must be 3, 5, 7, or 9")
                p = _parse_float(body, "p", 0.005, 0.0005, 0.02)
                max_shots = 5000 if distance == 9 else 20_000
                default_shots = 3000 if distance == 9 else 5000
                shots = _parse_int(body, "shots", default_shots, 100, max_shots)
                seed = _parse_int(body, "seed", 20261222, 0, 2**31 - 1)
                task = str(body.get("task", "surface_code:rotated_memory_x"))
                if task not in _ALLOWED_QEC_TASKS:
                    raise ValueError("unsupported Stim task")
                backend = str(body.get("backend", "auto"))
                if backend not in ("auto", "cpp", "numba"):
                    raise ValueError("backend must be auto, cpp, or numba")
                turbo_fastpath = bool(body.get("turbo_fastpath", True))
                default_naive = distance <= 7
                include_naive = bool(body.get("include_naive_bp", default_naive))
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                with _COMPUTE_LOCK:
                    res = run_qec_head_to_head(
                        distance=distance,
                        p=p,
                        shots=shots,
                        seed=seed,
                        task=task,
                        include_naive_bp=include_naive,
                        backend=backend,
                        turbo_fastpath=turbo_fastpath,
                    )
                self._send_json(HTTPStatus.OK, res)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "qec computation failed"})
            return

        if route == "/api/gross-live":
            try:
                code_name = str(body.get("code_name", "gross_144"))
                if code_name not in ("gross_144", "bb_72"):
                    raise ValueError("code_name must be gross_144 or bb_72")
                p = _parse_float(body, "p", 0.03, 0.001, 0.08)
                shots = _parse_int(body, "shots", 3000, 100, 20_000)
                seed = _parse_int(body, "seed", 20261222, 0, 2**31 - 1)
                noise_model = str(body.get("noise_model", "code_capacity"))
                if noise_model not in ("code_capacity", "phenomenological"):
                    raise ValueError("noise_model must be code_capacity or phenomenological")
                rounds = _parse_int(body, "rounds", 6, 2, 8)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                from pinforge.missions.qldpc_gross import run_live_gross_code_comparison
                from pinforge.native import cpp_available

                if not cpp_available():
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": "native C++17 kernel unavailable on this host"},
                    )
                    return
                with _COMPUTE_LOCK:
                    res = run_live_gross_code_comparison(
                        code_name=code_name,
                        p=p,
                        shots=shots,
                        seed=seed,
                        noise_model=noise_model,
                        rounds=rounds,
                    )
                self._send_json(HTTPStatus.OK, res)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "gross code computation failed"})
            return

        if route == "/api/search-index":
            try:
                query = str(body.get("query", "")).strip()
                if not query:
                    raise ValueError("query must be a non-empty string")
                if len(query) > 512:
                    raise ValueError("query exceeds 512 characters")
                top_k = _parse_int(body, "top_k", 8, 1, 25)
                index_key = str(body.get("index", "16x")).lower()
                if index_key not in ("16x", "32x"):
                    raise ValueError("index must be 16x or 32x")
                ratio = 16 if index_key == "16x" else 32
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                with _INDEX_LOCK:
                    idx = _get_cached_index(ratio)
                    if idx is None:
                        self._send_json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {
                                "available": False,
                                "status": "unavailable",
                                "index": index_key,
                                "error": "local compressed index not built on this machine",
                            },
                        )
                        return
                    res = idx.search(query, top_k=top_k)
                    st = idx.stats()
                res["available"] = True
                res["index"] = index_key
                res["n_vectors"] = st["n_vectors"]
                res["bytes_per_vec"] = st["bytes_per_vec"]
                res["packed_vectors_mb"] = st.get("packed_vectors_mb")
                res["compression_ratio_vs_active_fp32"] = st.get("compression_ratio_vs_active_fp32")
                res["scoring_backend"] = st.get("scoring_backend")
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "available": False,
                        "status": "unavailable",
                        "error": f"live index search unavailable ({type(exc).__name__})",
                    },
                )
            return

        if route == "/api/quant-live":
            try:
                ratio = _parse_int(body, "ratio", 16, 8, 32)
                if ratio not in (8, 16, 32):
                    raise ValueError("ratio must be 8, 16, or 32")
                n_vectors = _parse_int(body, "n_vectors", 3000, 200, 8000)
                seed = _parse_int(body, "seed", 20261222, 0, 2**31 - 1)
                dim = _parse_int(body, "dim", 256, 128, 512)
                if dim not in (128, 256, 512):
                    raise ValueError("dim must be 128, 256, or 512")
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                from pinforge.missions.vector_quant import run_live_quant_comparison

                with _COMPUTE_LOCK:
                    res = run_live_quant_comparison(
                        ratio=ratio,
                        n_vectors=n_vectors,
                        seed=seed,
                        dim=dim,
                    )
                self._send_json(HTTPStatus.OK, res)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "quant computation failed"})
            return

        if route == "/api/forge-live":
            try:
                mission_key = str(body.get("mission", "rosenbrock"))
                if mission_key not in ("rosenbrock", "vector_quant", "stim_qec"):
                    raise ValueError("mission must be rosenbrock, vector_quant, or stim_qec")
                n_gen = _parse_int(body, "n_generations", 4, 1, 8)
                pop_size = _parse_int(body, "pop_size", 6, 2, 12)
                seed = _parse_int(body, "seed", 20261222, 0, 2**31 - 1)
                use_live_arxiv = bool(body.get("use_live_arxiv", True))
                ratio = _parse_int(body, "ratio", 16, 8, 32)
                if ratio not in (8, 16, 32):
                    ratio = 16
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            try:
                with _COMPUTE_LOCK:
                    mission = build_interactive_mission(
                        mission_key,
                        seed=seed,
                        ratio=ratio,
                        dim=256,
                        val_shots=1500,
                        test_shots=3000,
                    )
                    compiler = PinForgeCompiler(use_live_arxiv=use_live_arxiv, arxiv_timeout_s=25)
                    report = compiler.forge(
                        mission,
                        n_generations=n_gen,
                        pop_size=pop_size,
                        seed=seed,
                    )
                self._send_json(HTTPStatus.OK, report.to_dict())
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "forge computation failed"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(host: str = "127.0.0.1", port: int = 8767) -> ThreadingHTTPServer:
    """Create a configured PinForge Studio ThreadingHTTPServer without starting the loop."""
    return _ReusableThreadingHTTPServer((host, int(port)), _PinForgeRequestHandler)


def serve(host: str = "127.0.0.1", port: int = 8767) -> None:
    """Launch the live PinForge Studio web server."""
    httpd = create_server(host=host, port=port)
    bound_host, bound_port = httpd.server_address[:2]
    print(f"PinForge Studio v{__version__} listening on http://{bound_host}:{bound_port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
