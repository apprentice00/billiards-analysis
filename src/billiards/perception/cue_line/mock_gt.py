"""Ground-truth mock cue line backend for decoupled metric development and ablation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, FramePerception, Line2D
from billiards.perception.base import BasePerceptor


@register_perceptor("cue_line", "mock_gt")
class MockGTCueLinePerceptor(BasePerceptor):
    requires = ()
    scope = "frame"
    cacheable = False

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self._labels: Optional[dict[str, Any]] = None

    def _load_labels(self, ctx: AnalysisContext) -> dict[str, Any]:
        if self._labels is not None:
            return self._labels
        gt_file = self.params.get("gt_file")
        if not gt_file:
            self._labels = {}
            return self._labels
        p = Path(gt_file)
        if not p.is_absolute():
            cfg_dir = Path(ctx.config.get("_config_dir", "."))
            candidate = cfg_dir.parent / p
            if candidate.exists():
                p = candidate
        if not p.exists():
            self._labels = {}
            return self._labels
        with open(p, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        self._labels = data if isinstance(data, dict) else {}
        return self._labels

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> Optional[Line2D]:
        labels = self._load_labels(ctx)
        entry = labels.get(ctx.meta.sample_id) or labels.get(Path(ctx.meta.sample_id).stem)
        if not isinstance(entry, dict):
            return None
        h = float(frame.shape[0])
        if "cue_line" in entry and entry["cue_line"] is not None:
            pts = entry["cue_line"]
            return Line2D(
                x1=float(pts[0][0]), y1=float(pts[0][1]),
                x2=float(pts[1][0]), y2=float(pts[1][1]),
                confidence=1.0, source="mock_gt_line",
            )
        if "cue_x0" in entry and entry["cue_x0"] is not None:
            return Line2D.vertical(x=float(entry["cue_x0"]), height=h, confidence=1.0, source="mock_gt_x0")
        return None
