"""Core framework: schema, config, registry, cache, and pipeline."""

from .config import load_config
from .pipeline import BilliardsPipeline
from .registry import register_metric, register_perceptor

__all__ = [
    "load_config",
    "BilliardsPipeline",
    "register_metric",
    "register_perceptor",
]
