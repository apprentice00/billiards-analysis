"""Base interface for all perception modules."""

from __future__ import annotations

from abc import ABC
from typing import Any

import numpy as np

from billiards.core.schema import AnalysisContext, FramePerception


class BasePerceptor(ABC):
    capability: str = ""
    backend: str = ""
    requires: tuple[str, ...] = ()
    scope: str = "frame"  # "frame" | "sequence"
    cacheable: bool = True

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = dict(params)

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> Any:
        raise NotImplementedError(f"{self.__class__.__name__} must implement run_frame().")

    def run_sequence(self, ctx: AnalysisContext) -> None:
        raise NotImplementedError(f"{self.__class__.__name__} must implement run_sequence().")
