"""Unified data contracts shared between perception backends and metric plugins."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np


@dataclass
class Keypoint:
    x: float
    y: float
    score: float = 1.0
    visible: bool = True

    def is_valid(self, min_score: float = 0.2) -> bool:
        return self.visible and self.score >= min_score and math.isfinite(self.x) and math.isfinite(self.y)

    def to_dict(self) -> dict[str, Any]:
        return {"x": round(float(self.x), 2), "y": round(float(self.y), 2), "score": round(float(self.score), 4), "visible": bool(self.visible)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Keypoint":
        return cls(x=float(d["x"]), y=float(d["y"]), score=float(d.get("score", 1.0)), visible=bool(d.get("visible", True)))


@dataclass
class PoseResult:
    keypoints: dict[str, Keypoint] = field(default_factory=dict)
    bbox: Optional[tuple[float, float, float, float]] = None  # (x1, y1, x2, y2)
    score: float = 1.0
    handedness: str = "unknown"  # "right" | "left" | "unknown"
    backend: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str, min_score: float = 0.0) -> Optional[Keypoint]:
        kp = self.keypoints.get(name)
        if kp is None or not kp.is_valid(min_score):
            return None
        return kp

    def get_foot_points(self, side: str, min_score: float = 0.2) -> dict[str, Optional[Keypoint]]:
        """
        Return normalized foot keypoints {'ankle', 'heel', 'toe'} for 'left' or 'right'.
        Automatically fuses big_toe / small_toe / foot_index across different pose backends.
        """
        ankle = self.get(f"{side}_ankle", min_score)
        heel = self.get(f"{side}_heel", min_score)
        foot_idx = self.get(f"{side}_foot_index", min_score)
        big_toe = self.get(f"{side}_big_toe", min_score)
        small_toe = self.get(f"{side}_small_toe", min_score)

        toe: Optional[Keypoint] = None
        if big_toe is not None and small_toe is not None:
            w1, w2 = big_toe.score, small_toe.score
            ws = max(1e-6, w1 + w2)
            toe = Keypoint(
                x=(big_toe.x * w1 + small_toe.x * w2) / ws,
                y=(big_toe.y * w1 + small_toe.y * w2) / ws,
                score=max(w1, w2),
            )
        elif big_toe is not None:
            toe = big_toe
        elif small_toe is not None:
            toe = small_toe
        elif foot_idx is not None:
            toe = foot_idx

        return {"ankle": ankle, "heel": heel, "toe": toe}

    def to_dict(self) -> dict[str, Any]:
        return {
            "keypoints": {k: v.to_dict() for k, v in self.keypoints.items()},
            "bbox": [round(float(v), 2) for v in self.bbox] if self.bbox is not None else None,
            "score": round(float(self.score), 4),
            "handedness": self.handedness,
            "backend": self.backend,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PoseResult":
        bbox = tuple(float(v) for v in d["bbox"]) if d.get("bbox") is not None else None
        return cls(
            keypoints={k: Keypoint.from_dict(v) for k, v in d.get("keypoints", {}).items()},
            bbox=bbox,  # type: ignore[arg-type]
            score=float(d.get("score", 1.0)),
            handedness=str(d.get("handedness", "unknown")),
            backend=str(d.get("backend", "")),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class Line2D:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def vertical(cls, x: float, height: float, confidence: float = 1.0, source: str = "", meta: Optional[dict[str, Any]] = None) -> "Line2D":
        return cls(x1=float(x), y1=0.0, x2=float(x), y2=float(height), confidence=confidence, source=source, meta=meta or {})

    def x_at_y(self, y: float) -> float:
        dy = self.y2 - self.y1
        if abs(dy) < 1e-6:
            return 0.5 * (self.x1 + self.x2)
        t = (y - self.y1) / dy
        return self.x1 + t * (self.x2 - self.x1)

    def angle_from_vertical_deg(self) -> float:
        dx = self.x2 - self.x1
        dy = self.y2 - self.y1
        if abs(dy) < 1e-6:
            return 90.0 if dx >= 0 else -90.0
        if dy < 0:
            dx, dy = -dx, -dy
        return math.degrees(math.atan2(dx, dy))

    def to_dict(self) -> dict[str, Any]:
        return {
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Line2D":
        return cls(
            x1=float(d["x1"]),
            y1=float(d["y1"]),
            x2=float(d["x2"]),
            y2=float(d["y2"]),
            confidence=float(d.get("confidence", 1.0)),
            source=str(d.get("source", "")),
            meta=dict(d.get("meta", {})),
        )


@dataclass
class ScaleResult:
    pixels: float
    source: str
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"pixels": round(float(self.pixels), 2), "source": self.source, "confidence": round(float(self.confidence), 4)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScaleResult":
        return cls(pixels=float(d["pixels"]), source=str(d.get("source", "")), confidence=float(d.get("confidence", 1.0)))


@dataclass
class FramePerception:
    pose: Optional[PoseResult] = None
    cue_line: Optional[Line2D] = None
    scale: Optional[ScaleResult] = None
    extras: dict[str, Any] = field(default_factory=dict)

    def get_capability(self, cap: str) -> Any:
        if cap == "pose":
            return self.pose
        if cap == "cue_line":
            return self.cue_line
        if cap == "scale":
            return self.scale
        return self.extras.get(cap)

    def set_capability(self, cap: str, value: Any) -> None:
        if cap == "pose":
            self.pose = value
        elif cap == "cue_line":
            self.cue_line = value
        elif cap == "scale":
            self.scale = value
        else:
            self.extras[cap] = value


@dataclass
class SampleMeta:
    sample_id: str
    path: str
    width: int
    height: int
    is_video: bool = False
    fps: float = 0.0
    source_fps: float = 0.0
    sample_step: int = 1
    num_frames: int = 1
    view: str = "rear"
    frame_idx: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MetricResult:
    metric_id: str
    name: str
    status: str  # "ok" | "low_conf" | "skipped" | "error"
    value: Optional[float] = None
    unit: str = ""
    confidence: float = 0.0
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    grade: str = ""
    grade_label: str = ""
    advice: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "name": self.name,
            "status": self.status,
            "value": round(float(self.value), 4) if self.value is not None else None,
            "unit": self.unit,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "grade": self.grade,
            "grade_label": self.grade_label,
            "advice": self.advice,
            "details": self.details,
        }


@dataclass
class AnalysisContext:
    meta: SampleMeta
    config: dict[str, Any]
    frames: list[np.ndarray]
    perceptions: list[FramePerception] = field(default_factory=list)
    events: dict[str, Any] = field(default_factory=dict)
    key_frame_idx: int = 0
    handedness: str = "right"  # resolved handedness ("right" | "left")

    def __post_init__(self) -> None:
        if not self.perceptions:
            self.perceptions = [FramePerception() for _ in range(len(self.frames))]

    @property
    def key_frame(self) -> np.ndarray:
        return self.frames[self.key_frame_idx]

    @property
    def key_perception(self) -> FramePerception:
        return self.perceptions[self.key_frame_idx]

    def metric_params(self, metric_id: str) -> dict[str, Any]:
        return dict(self.config.get("metrics", {}).get("params", {}).get(metric_id, {}))


@dataclass
class AnalysisReport:
    meta: SampleMeta
    handedness: str
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    events: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": self.meta.to_dict(),
            "handedness": self.handedness,
            "events": self.events,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }
