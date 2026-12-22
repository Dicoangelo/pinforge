"""Pure-stdlib live HTTP/JSON API server for PinForge Studio v1.0.0."""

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
_COMPUTE_LOCK = threading.Lock()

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
    env["sealed_benchmarks_available"] = {
        "stim_qec": (_BENCHMARKS_DIR / "stim_qec_results.json").is_file(),
        "vector_quant": (_BENCHMARKS_DIR / "vector_quant_results.json").is_file(),
    }
    return env


def _sealed_results_payload() -> dict[str, Any]:
    qec = _load_sealed_benchmark("stim_qec_results.json")
    vq = _load_sealed_benchmark("vector_quant_results.json")
    return {
        "version": __version__,
        "stim_qec": qec if qec is not None else {"available": False},
        "vector_quant": vq if vq is not None else {"available": False},
    }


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
                distance = _parse_int(body, "distance", 5, 3, 7)
                if distance not in (3, 5, 7):
                    raise ValueError("distance must be 3, 5, or 7")
                p = _parse_float(body, "p", 0.005, 0.0005, 0.02)
                shots = _parse_int(body, "shots", 5000, 100, 25_000)
                seed = _parse_int(body, "seed", 20261222, 0, 2**31 - 1)
                task = str(body.get("task", "surface_code:rotated_memory_x"))
                if task not in _ALLOWED_QEC_TASKS:
                    raise ValueError("unsupported Stim task")
                include_naive = bool(body.get("include_naive_bp", True))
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
                    )
                self._send_json(HTTPStatus.OK, res)
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "qec computation failed"})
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
