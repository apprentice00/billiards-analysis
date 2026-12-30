"""Decorator-based plugin registry for perception backends and metric plugins."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Any, Callable, Type

PERCEPTOR_REGISTRY: dict[tuple[str, str], Type[Any]] = {}
METRIC_REGISTRY: dict[str, Type[Any]] = {}
_DISCOVERED = False


def register_perceptor(capability: str, backend: str) -> Callable[[Type[Any]], Type[Any]]:
    def decorator(cls: Type[Any]) -> Type[Any]:
        cls.capability = capability
        cls.backend = backend
        PERCEPTOR_REGISTRY[(capability, backend)] = cls
        return cls
    return decorator


def register_metric(cls: Type[Any]) -> Type[Any]:
    metric_id = getattr(cls, "id", None)
    if not metric_id:
        raise ValueError(f"Metric class {cls.__name__} must define a non-empty 'id'.")
    METRIC_REGISTRY[metric_id] = cls
    return cls


def autodiscover() -> None:
    """Import all submodules in perception and metrics so decorators execute."""
    global _DISCOVERED
    if _DISCOVERED:
        return
    for pkg_name in ("billiards.perception", "billiards.metrics"):
        pkg = importlib.import_module(pkg_name)
        pkg_path = getattr(pkg, "__path__", None)
        if not pkg_path:
            continue
        for mod_info in pkgutil.walk_packages(pkg_path, prefix=f"{pkg_name}."):
            importlib.import_module(mod_info.name)
    _DISCOVERED = True


def create_perceptor(capability: str, backend: str, params: dict[str, Any]) -> Any:
    autodiscover()
    key = (capability, backend)
    if key not in PERCEPTOR_REGISTRY:
        available = [b for (c, b) in PERCEPTOR_REGISTRY if c == capability]
        raise KeyError(f"Unknown perceptor backend '{backend}' for capability '{capability}'. Available: {available}")
    return PERCEPTOR_REGISTRY[key](params)


def create_metric(metric_id: str) -> Any:
    autodiscover()
    if metric_id not in METRIC_REGISTRY:
        raise KeyError(f"Unknown metric '{metric_id}'. Available: {sorted(METRIC_REGISTRY.keys())}")
    return METRIC_REGISTRY[metric_id]()
