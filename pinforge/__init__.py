"""PinForge: autonomous cross-silo R&D compiler."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pinforge.compiler import (
    BenchmarkMission,
    CandidateSpec,
    EvalResult,
    ForgeReport,
    PinForgeCompiler,
    RosenbrockParetoMission,
)

if TYPE_CHECKING:
    from pinforge.kv_cache import PinForgeKVCache
    from pinforge.sinter_decoder import PinForgeSinterDecoder

__version__ = "1.4.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "PinForgeKVCache": ("pinforge.kv_cache", "PinForgeKVCache"),
    "PinForgeSinterDecoder": ("pinforge.sinter_decoder", "PinForgeSinterDecoder"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    "BenchmarkMission",
    "CandidateSpec",
    "EvalResult",
    "ForgeReport",
    "PinForgeCompiler",
    "PinForgeKVCache",
    "PinForgeSinterDecoder",
    "RosenbrockParetoMission",
    "__version__",
]
