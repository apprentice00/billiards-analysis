"""Optional MediaPipe Pose backend (33 landmarks including heel and foot_index)."""

from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, FramePerception, Keypoint, PoseResult
from billiards.perception.base import BasePerceptor
from billiards.perception.pose.utils import infer_handedness_rear

MP_NAMES: dict[int, str] = {
    0: "nose",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


@register_perceptor("pose", "mediapipe")
class MediaPipePosePerceptor(BasePerceptor):
    requires = ()
    scope = "frame"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self._pose = None

    def _ensure_model(self) -> Any:
        if self._pose is not None:
            return self._pose
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required for pose backend 'mediapipe'. "
                "Install it with: pip install mediapipe"
            ) from exc

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed mediapipe build does not expose mp.solutions. "
                "Please switch pose.backend to 'rtmlib' or install mediapipe with legacy solutions."
            )
        complexity = int(self.params.get("model_complexity", 2))
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=complexity,
            enable_segmentation=False,
            min_detection_confidence=float(self.params.get("min_detection_confidence", 0.3)),
        )
        return self._pose

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> Optional[PoseResult]:
        pose = self._ensure_model()
        h, w = frame.shape[:2]
        min_score = float(self.params.get("min_score", 0.25))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)
        if not res.pose_landmarks:
            return None

        kpt_map: dict[str, Keypoint] = {}
        xs, ys, scores = [], [], []
        for idx, name in MP_NAMES.items():
            lm = res.pose_landmarks.landmark[idx]
            x, y = float(lm.x * w), float(lm.y * h)
            s = float(getattr(lm, "visibility", 1.0))
            vis = s > 0.05 and (-0.05 * w <= x <= 1.05 * w) and (-0.05 * h <= y <= 1.05 * h)
            kpt_map[name] = Keypoint(x=x, y=y, score=s, visible=vis)
            if s >= min_score and vis:
                xs.append(x)
                ys.append(y)
                scores.append(s)

        if not xs:
            return None
        return PoseResult(
            keypoints=kpt_map,
            bbox=(min(xs), min(ys), max(xs), max(ys)),
            score=float(np.mean(scores)),
            handedness=infer_handedness_rear(kpt_map, min_score=min_score),
            backend="mediapipe:pose",
        )
