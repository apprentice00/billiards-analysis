"""Estimate a dimensionless normalization scale (pixels) from pose keypoints."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, FramePerception, ScaleResult
from billiards.perception.base import BasePerceptor


@register_perceptor("scale", "body_scale")
class BodyScalePerceptor(BasePerceptor):
    requires = ("pose",)
    scope = "frame"

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> ScaleResult:
        h, w = frame.shape[:2]
        min_score = float(self.params.get("min_score", 0.25))
        pose = fp.pose

        if pose is not None:
            # 1. Preferred: hip width (most stable in rear bent-over billiards stance)
            lh = pose.get("left_hip", min_score)
            rh = pose.get("right_hip", min_score)
            if lh is not None and rh is not None:
                dist = math.hypot(rh.x - lh.x, rh.y - lh.y)
                if dist > w * 0.05:
                    return ScaleResult(pixels=dist, source="hip_width", confidence=min(lh.score, rh.score))

            # 2. Fallback: shoulder width
            ls = pose.get("left_shoulder", min_score)
            rs = pose.get("right_shoulder", min_score)
            if ls is not None and rs is not None:
                dist = math.hypot(rs.x - ls.x, rs.y - ls.y)
                if dist > w * 0.05:
                    return ScaleResult(pixels=dist * 0.85, source="shoulder_width", confidence=min(ls.score, rs.score) * 0.9)

            # 3. Fallback: person bounding box width
            if pose.bbox is not None:
                bw = pose.bbox[2] - pose.bbox[0]
                if bw > w * 0.10:
                    return ScaleResult(pixels=bw * 0.50, source="pose_bbox", confidence=0.5)

        return ScaleResult(pixels=w * 0.35, source="image_width_fallback", confidence=0.2)
