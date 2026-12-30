"""Rear-view baseline cue line perceptor: cue wrist anchor + optional dark circular cue-butt refinement."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext, FramePerception, Line2D
from billiards.perception.base import BasePerceptor


def _find_cue_butt_circle(frame_bgr: np.ndarray, cx: float, cy: float, roi_r: int, scale_px: float) -> Optional[tuple[float, float, float, float]]:
    """
    Search for a small dark, low-saturation circular cue-butt end-cap near the grip wrist.
    Returns (bx, by, radius, score) in global coordinates or None.
    """
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(cx - roi_r))
    y1 = max(0, int(cy - roi_r))
    x2 = min(w, int(cx + roi_r))
    y2 = min(h, int(cy + roi_r))
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return None

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Dark, neutral-colored region relative to local brightness (rubber bumper of cue butt)
    thr = min(85, max(35, int(np.percentile(blur, 22))))
    dark = ((blur < thr) & (hsv[..., 1] < 100)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_r = max(3.5, scale_px * 0.015)
    max_r = max(14.0, scale_px * 0.085)

    best = None
    best_score = 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * min_r * min_r or area > math.pi * max_r * max_r:
            continue
        peri = cv2.arcLength(cnt, True)
        if peri < 1e-3:
            continue
        circularity = 4.0 * math.pi * area / (peri * peri)
        if circularity < 0.58:
            continue
        (lx, ly), rad = cv2.minEnclosingCircle(cnt)
        if rad < min_r or rad > max_r:
            continue
        gx, gy = lx + x1, ly + y1
        dist = math.hypot(gx - cx, gy - cy)
        dist_factor = max(0.0, 1.0 - dist / max(1.0, float(roi_r)))
        score = circularity * 0.65 + dist_factor * 0.35
        if score > best_score and score > 0.62:
            best_score = score
            best = (float(gx), float(gy), float(rad), float(score))
    return best


@register_perceptor("cue_line", "wrist_butt")
class WristButtCueLinePerceptor(BasePerceptor):
    requires = ("pose", "scale")
    scope = "frame"

    def run_frame(self, frame: np.ndarray, fp: FramePerception, ctx: AnalysisContext, frame_idx: int) -> Optional[Line2D]:
        pose = fp.pose
        if pose is None:
            return None

        h, w = frame.shape[:2]
        side = ctx.handedness if ctx.handedness in ("right", "left") else "right"
        min_score = float(self.params.get("min_score", 0.2))
        wrist = pose.get(f"{side}_wrist", min_score)
        elbow = pose.get(f"{side}_elbow", min_score)

        scale_px = fp.scale.pixels if fp.scale is not None else w * 0.35
        vertical_only = bool(self.params.get("vertical_only", True))
        butt_search = bool(self.params.get("butt_search", True))
        butt_roi_scale = float(self.params.get("butt_roi_scale", 0.28))
        butt_blend = float(self.params.get("butt_blend", 0.65))

        meta: dict = {"side": side, "butt_detected": False}
        anchor_x: Optional[float] = None
        anchor_y: Optional[float] = None
        conf = 0.0
        source = ""

        if wrist is not None:
            anchor_x, anchor_y = wrist.x, wrist.y
            conf = wrist.score
            source = "wrist"
            if butt_search:
                roi_r = max(24, int(scale_px * butt_roi_scale))
                meta["butt_roi"] = [
                    max(0, int(wrist.x - roi_r)),
                    max(0, int(wrist.y - roi_r)),
                    min(w, int(wrist.x + roi_r)),
                    min(h, int(wrist.y + roi_r)),
                ]
                butt = _find_cue_butt_circle(frame, wrist.x, wrist.y, roi_r, scale_px)
                if butt is not None:
                    bx, by, br, bs = butt
                    anchor_x = butt_blend * bx + (1.0 - butt_blend) * wrist.x
                    anchor_y = butt_blend * by + (1.0 - butt_blend) * wrist.y
                    conf = max(conf, bs)
                    source = "wrist+butt"
                    meta["butt_detected"] = True
                    meta["butt_circle"] = [round(bx, 1), round(by, 1), round(br, 1)]
        elif elbow is not None:
            anchor_x, anchor_y = elbow.x, elbow.y
            conf = elbow.score * 0.6
            source = "elbow_fallback"
        else:
            return None

        meta["anchor"] = [round(anchor_x, 1), round(anchor_y, 1)]

        if not vertical_only and elbow is not None and wrist is not None and (anchor_y - elbow.y) > scale_px * 0.15:
            # Extend forearm direction slightly (clamped to avoid huge lever-arm error at floor)
            dx = anchor_x - elbow.x
            dy = anchor_y - elbow.y
            slope = dx / dy
            max_slope = 0.22  # ~12 deg clamp
            slope = max(-max_slope, min(max_slope, slope))
            x_top = anchor_x + slope * (0.0 - anchor_y)
            x_bot = anchor_x + slope * (h - anchor_y)
            return Line2D(x1=x_top, y1=0.0, x2=x_bot, y2=float(h), confidence=conf, source=f"{source}_tilt", meta=meta)

        return Line2D.vertical(x=anchor_x, height=float(h), confidence=conf, source=f"{source}_vertical", meta=meta)
