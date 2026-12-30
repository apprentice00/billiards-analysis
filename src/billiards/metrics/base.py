"""Base interface for all independently developed metric plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from billiards.core.schema import AnalysisContext, MetricResult


class BaseMetric(ABC):
    id: str = ""
    name: str = ""
    mode: str = "frame"                 # "frame" | "sequence"
    supported_views: tuple[str, ...] = ("rear",)
    requires: tuple[str, ...] = ()

    @abstractmethod
    def compute(self, ctx: AnalysisContext) -> MetricResult:
        raise NotImplementedError

    def draw(self, vis: np.ndarray, result: MetricResult, ctx: AnalysisContext) -> np.ndarray:
        """Optional per-metric visual overlay layer."""
        return vis
