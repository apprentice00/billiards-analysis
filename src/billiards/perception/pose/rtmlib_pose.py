"""RTMLib BodyWithFeet (Halpe26) pose backend: lightweight ONNX runtime with native foot keypoints."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, FramePerception, Keypoint, PoseResult
from billiards.perception.base import BasePerceptor
from billiards.perception.pose.utils import infer_handedness_rear, select_main_player

# Halpe26 keypoint index mapping (includes big_toe, small_toe, heel on both feet)
HALPE26_NAMES: dict[int, str] = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    5: "left_shoulder",
    6: "right_shoulder",
    7: "left_elbow",
    8: "right_elbow",
    9: "left_wrist",
    10: "right_wrist",
    11: "left_hip",
    12: "right_hip",
    13: "left_knee",
    14: "right_knee",
    15: "left_ankle",
    16: "right_ankle",
    17: "head",
    18: "neck",
    19: "hip",
    20: "left_big_toe",
    21: "right_big_toe",
    22: "left_small_toe",
    23: "right_small_toe",
    24: "left_heel",
    25: "right_heel",
}


@register_perceptor("pose", "rtmlib")
class RTMLibPosePerceptor(BasePerceptor):
    requires = ()
    scope = "frame"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self._model = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from rtmlib import BodyWithFeet
        except ImportError as exc:
            raise ImportError(
                "rtmlib is required for pose backend 'rtmlib'. "
                "Install it with: pip install rtmlib onnxruntime"
            ) from exc

        mode = str(self.params.get("mode", "balanced"))
        backend_engine = str(self.params.get("backend_engine", "onnxruntime"))
        device = str(self.params.get("device", "cpu"))
        self._model = BodyWithFeet(
            to_openpose=False,
            mode=mode,
            backend=backend_engine,
            device=device,
        )
        return self._model

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> Optional[PoseResult]:
        model = self._ensure_model()
        h, w = frame.shape[:2]
        min_score = float(self.params.get("min_score", 0.25))

        keypoints_arr, scores_arr = model(frame)
        if keypoints_arr is None or len(keypoints_arr) == 0:
            return None

        candidates: list[PoseResult] = []
        for person_kpts, person_scores in zip(keypoints_arr, scores_arr):
            kpt_map: dict[str, Keypoint] = {}
            xs, ys, valid_scores = [], [], []
            for idx, name in HALPE26_NAMES.items():
                if idx >= len(person_kpts):
                    continue
                x, y = float(person_kpts[idx][0]), float(person_kpts[idx][1])
                s = float(person_scores[idx])
                # Clamp visibility flag when score is non-trivial
                vis = s > 0.05 and (-0.05 * w <= x <= 1.05 * w) and (-0.05 * h <= y <= 1.05 * h)
                kpt_map[name] = Keypoint(x=x, y=y, score=s, visible=vis)
                if s >= min_score and vis:
                    xs.append(x)
                    ys.append(y)
                    valid_scores.append(s)

            if not xs:
                continue
            bbox = (min(xs), min(ys), max(xs), max(ys))
            mean_score = float(np.mean(valid_scores)) if valid_scores else 0.0
            handed = infer_handedness_rear(kpt_map, min_score=min_score)
            candidates.append(
                PoseResult(
                    keypoints=kpt_map,
                    bbox=bbox,
                    score=mean_score,
                    handedness=handed,
                    backend="rtmlib:BodyWithFeet",
                    meta={"num_detected_persons": int(len(keypoints_arr))},
                )
            )

        return select_main_player(candidates, w, h)
