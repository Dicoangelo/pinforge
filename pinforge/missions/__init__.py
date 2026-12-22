"""Mission registry for PinForge with safe optional-dependency imports."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pinforge.compiler import BenchmarkMission, RosenbrockParetoMission


def _import_stim_qec() -> type[BenchmarkMission] | None:
    try:
        from pinforge.missions.stim_qec import StimQECMission

        return StimQECMission
    except Exception:
        return None


def _import_vector_quant() -> type[BenchmarkMission] | None:
    try:
        from pinforge.missions.vector_quant import VectorQuantMission

        return VectorQuantMission
    except Exception:
        return None


_LOADERS: dict[str, Callable[[], type[BenchmarkMission] | None]] = {
    "rosenbrock": lambda: RosenbrockParetoMission,
    "stim_qec": _import_stim_qec,
    "vector_quant": _import_vector_quant,
}


def list_available_missions() -> dict[str, bool]:
    """Return mapping of registered mission keys to whether their dependencies load cleanly."""
    return {key: (loader() is not None) for key, loader in _LOADERS.items()}


def load_mission(name: str, **kwargs: Any) -> BenchmarkMission:
    """Instantiate a registered BenchmarkMission by name."""
    loader = _LOADERS.get(name)
    if loader is None:
        known = ", ".join(sorted(_LOADERS))
        raise KeyError(f"Unknown mission {name!r}; expected one of: {known}")
    cls = loader()
    if cls is None:
        raise ImportError(
            f"Mission {name!r} is unavailable (module not installed or optional dependency missing)."
        )
    return cls(**kwargs)


__all__ = ["BenchmarkMission", "list_available_missions", "load_mission"]
