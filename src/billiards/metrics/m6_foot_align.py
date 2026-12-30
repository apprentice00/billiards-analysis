"""M6: Support foot alignment with the cue/potting line (脚踩进球线)."""

from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np

from billiards.core.registry import register_metric
from billiards.core.schema import AnalysisContext, Keypoint, MetricResult
from billiards.metrics.base import BaseMetric


def _draw_dashed_line(img: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, dash: int = 16, gap: int = 10) -> None:
    x1, y1 = p1
    x2, y2 = p2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    step = dash + gap
    n_steps = int(dist // step) + 1
    for i in range(n_steps):
        t0 = (i * step) / dist
        t1 = min(1.0, (i * step + dash) / dist)
        if t0 >= 1.0:
            break
        sx, sy = int(round(x1 + t0 * (x2 - x1))), int(round(y1 + t0 * (y2 - y1)))
        ex, ey = int(round(x1 + t1 * (x2 - x1))), int(round(y1 + t1 * (y2 - y1)))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)


def _smooth_3pt_median(vals: list[float]) -> list[float]:
    n = len(vals)
    if n < 3:
        return list(vals)
    out = [vals[0]]
    for i in range(1, n - 1):
        tri = sorted((vals[i - 1], vals[i], vals[i + 1]))
        out.append(tri[1])
    out.append(vals[-1])
    return out


def _extract_frame_measurement(
    fp: Any,
    side: str,
    img_width: int,
    min_kpt_conf: float,
    shoe_pad_ratio: float,
    min_foot_span_ratio: float,
) -> tuple[Optional[dict[str, Any]], str]:
    """Extract foot span and potting-line intersection for a single frame."""
    pose = fp.pose
    cue_line = fp.cue_line
    scale = fp.scale

    if pose is None:
        return None, "no_pose"
    if cue_line is None:
        return None, "no_cue_line"

    scale_px = scale.pixels if scale is not None else img_width * 0.35
    scale_src = scale.source if scale is not None else "fallback"

    foot = pose.get_foot_points(side, min_score=min_kpt_conf)
    ankle: Optional[Keypoint] = foot["ankle"]
    heel: Optional[Keypoint] = foot["heel"]
    toe: Optional[Keypoint] = foot["toe"]

    degraded = False
    reason = ""
    foot_ratio: Optional[float] = None
    orientation = "horizontal"

    if heel is not None and toe is not None:
        y_foot = 0.5 * (heel.y + toe.y)
        raw_span = abs(toe.x - heel.x)
        foot_conf = float(min(heel.score, toe.score))
        if raw_span < scale_px * min_foot_span_ratio:
            orientation = "vertical"
            est_w = scale_px * 0.22
            cx = 0.5 * (heel.x + toe.x)
            foot_min_x = cx - est_w * 0.5
            foot_max_x = cx + est_w * 0.5
        else:
            pad = raw_span * shoe_pad_ratio
            foot_min_x = min(heel.x, toe.x) - pad
            foot_max_x = max(heel.x, toe.x) + pad
        foot_center_x = 0.5 * (foot_min_x + foot_max_x)
    else:
        avail = [p for p in (heel, toe, ankle) if p is not None]
        if not avail:
            return None, "no_foot"
        degraded = True
        reason = "脚跟或脚尖关键点缺失，已使用可见脚踝/单点近似估算"
        orientation = "approx"
        cx = float(np.mean([p.x for p in avail]))
        y_foot = float(np.mean([p.y for p in avail]))
        foot_conf = float(np.mean([p.score for p in avail])) * 0.6
        est_w = max(scale_px * 0.30, (max(p.x for p in avail) - min(p.x for p in avail)) * 1.4)
        foot_min_x = cx - est_w * 0.5
        foot_max_x = cx + est_w * 0.5
        foot_center_x = cx

    x_line = float(cue_line.x_at_y(y_foot))
    if heel is not None and toe is not None and abs(toe.x - heel.x) >= scale_px * min_foot_span_ratio:
        foot_ratio = (x_line - heel.x) / (toe.x - heel.x)

    return {
        "x_line": x_line,
        "y_foot": y_foot,
        "foot_min_x": foot_min_x,
        "foot_max_x": foot_max_x,
        "foot_center_x": foot_center_x,
        "foot_conf": foot_conf,
        "cue_conf": float(cue_line.confidence),
        "scale_px": float(scale_px),
        "scale_src": scale_src,
        "cue_src": cue_line.source,
        "cue_angle_deg": float(cue_line.angle_from_vertical_deg()),
        "orientation": orientation,
        "foot_ratio": foot_ratio,
        "degraded": degraded,
        "reason": reason,
        "heel": [round(heel.x, 1), round(heel.y, 1)] if heel is not None else None,
        "toe": [round(toe.x, 1), round(toe.y, 1)] if toe is not None else None,
        "ankle": [round(ankle.x, 1), round(ankle.y, 1)] if ankle is not None else None,
    }, "ok"


@register_metric
class M6FootAlign(BaseMetric):
    id = "m6_foot_align"
    name = "支撑脚踩进球线 (M6)"
    mode = "frame"
    supported_views = ("rear",)
    requires = ("pose", "scale", "aim_window", "cue_line")

    def compute(self, ctx: AnalysisContext) -> MetricResult:
        params = ctx.metric_params(self.id)
        min_kpt_conf = float(params.get("min_kpt_conf", 0.20))
        shoe_pad_ratio = float(params.get("shoe_pad_ratio", 0.08))
        margin_ratio = float(params.get("margin_ratio", 0.03))
        min_foot_span_ratio = float(params.get("min_foot_span_ratio", 0.08))
        aim_gate = bool(params.get("aim_gate", True))
        foot_drift_threshold = float(params.get("foot_drift_threshold", 0.15))

        side = ctx.handedness if ctx.handedness in ("right", "left") else "right"
        aim_info = ctx.events.get("aim_window") if isinstance(ctx.events.get("aim_window"), dict) else None

        if aim_gate and aim_info is not None and not aim_info.get("window_indices"):
            reason = str(aim_info.get("reason") or "未处于俯身瞄准姿态")
            return MetricResult(
                metric_id=self.id,
                name=self.name,
                status="skipped",
                reason=reason,
                details={
                    "support_side": side,
                    "aim_gate_rejected": True,
                    "torso_ratio": aim_info.get("torso_ratio", aim_info.get("median_torso_ratio")),
                },
            )

        if aim_info is not None and aim_info.get("window_indices"):
            window_indices = [int(i) for i in aim_info["window_indices"] if 0 <= int(i) < len(ctx.perceptions)]
            segment_indices = [int(i) for i in aim_info.get("segment_indices", window_indices) if 0 <= int(i) < len(ctx.perceptions)]
        else:
            window_indices = [ctx.key_frame_idx]
            segment_indices = [ctx.key_frame_idx]

        valid_entries: list[tuple[int, dict[str, Any]]] = []
        fail_counts = {"no_pose": 0, "no_cue_line": 0, "no_foot": 0}
        for idx in window_indices:
            m, tag = _extract_frame_measurement(
                ctx.perceptions[idx],
                side=side,
                img_width=ctx.meta.width,
                min_kpt_conf=min_kpt_conf,
                shoe_pad_ratio=shoe_pad_ratio,
                min_foot_span_ratio=min_foot_span_ratio,
            )
            if m is not None:
                valid_entries.append((idx, m))
            elif tag in fail_counts:
                fail_counts[tag] += 1

        if not valid_entries:
            if fail_counts["no_foot"] > 0:
                reason = f"支撑脚（{'右脚' if side == 'right' else '左脚'}）被遮挡或未入画"
            elif fail_counts["no_cue_line"] > 0:
                reason = "未检测到进球线/持杆手位置"
            else:
                reason = "未检测到球员人体姿态"
            return MetricResult(metric_id=self.id, name=self.name, status="skipped", reason=reason)

        non_degraded = [(idx, m) for idx, m in valid_entries if not m["degraded"]]
        used_entries = non_degraded if non_degraded else valid_entries
        used_ms = [m for _, m in used_entries]

        status = "low_conf" if not non_degraded else "ok"
        reason = used_ms[0]["reason"] if not non_degraded else ""

        if len(used_ms) == 1:
            rep_idx, rep = used_entries[0]
            x_line = rep["x_line"]
            y_foot = rep["y_foot"]
            foot_min_x = rep["foot_min_x"]
            foot_max_x = rep["foot_max_x"]
            foot_center_x = rep["foot_center_x"]
            foot_conf = rep["foot_conf"]
            cue_conf = rep["cue_conf"]
            scale_px = rep["scale_px"]
            scale_src = rep["scale_src"]
            cue_src = rep["cue_src"]
            cue_angle_deg = rep["cue_angle_deg"]
            orientation = rep["orientation"]
            foot_ratio = rep["foot_ratio"]
            heel_pt, toe_pt, ankle_pt = rep["heel"], rep["toe"], rep["ankle"]
        else:
            # Pick representative frame closest to ctx.key_frame_idx for visualization anchoring
            rep_idx, rep = min(used_entries, key=lambda pair: abs(pair[0] - ctx.key_frame_idx))

            # Aggregate relative to x_line per frame so handheld camera pan/shake cancels out
            rel_min = float(np.median([m["foot_min_x"] - m["x_line"] for m in used_ms]))
            rel_max = float(np.median([m["foot_max_x"] - m["x_line"] for m in used_ms]))
            x_line = float(rep["x_line"])
            y_foot = float(rep["y_foot"])
            foot_min_x = x_line + rel_min
            foot_max_x = x_line + rel_max
            foot_center_x = 0.5 * (foot_min_x + foot_max_x)
            foot_conf = float(np.median([m["foot_conf"] for m in used_ms]))
            cue_conf = float(np.median([m["cue_conf"] for m in used_ms]))
            scale_px = float(np.median([m["scale_px"] for m in used_ms]))
            cue_angle_deg = float(np.median([m["cue_angle_deg"] for m in used_ms]))

            ratios = [m["foot_ratio"] for m in used_ms if m["foot_ratio"] is not None]
            foot_ratio = float(np.median(ratios)) if ratios else None

            scale_src = rep["scale_src"]
            cue_src = rep["cue_src"]
            orientations = [m["orientation"] for m in used_ms]
            orientation = max(set(orientations), key=orientations.count)
            heel_pt, toe_pt, ankle_pt = rep["heel"], rep["toe"], rep["ankle"]

        tol_px = scale_px * margin_ratio
        is_on_line = (foot_min_x - tol_px) <= x_line <= (foot_max_x + tol_px)
        if is_on_line:
            signed_edge_offset_px = 0.0
            direction = "on_line"
        elif x_line < foot_min_x - tol_px:
            signed_edge_offset_px = foot_min_x - x_line
            direction = "foot_right"
        else:
            signed_edge_offset_px = -(x_line - foot_max_x)
            direction = "foot_left"

        edge_offset_ratio = abs(signed_edge_offset_px) / max(1.0, scale_px)
        center_offset_ratio = (foot_center_x - x_line) / max(1.0, scale_px)
        overall_conf = float(min(1.0, max(0.0, 0.55 * foot_conf + 0.45 * cue_conf)))
        if status == "ok" and overall_conf < 0.35:
            status = "low_conf"
            reason = reason or "关键点或进球线置信度偏低"

        # Lightweight bonus diagnostic: check whether the support foot shifted noticeably during
        # the pre-shot aiming segment (measured relative to the opposite foot, or hip center fallback,
        # so it is invariant to both handheld camera pan and practice-stroke wrist motion).
        foot_drift_ratio: Optional[float] = None
        foot_moved = False
        extra_advice = ""
        other_side = "left" if side == "right" else "right"
        if len(segment_indices) >= 3:
            seg_rel_cxs: list[float] = []
            for idx in segment_indices:
                fp_s = ctx.perceptions[idx]
                if fp_s.pose is None:
                    continue
                ft = fp_s.pose.get_foot_points(side, min_score=min_kpt_conf)
                pts = [p for p in (ft["heel"], ft["toe"]) if p is not None]
                if len(pts) == 2:
                    fcx = 0.5 * (pts[0].x + pts[1].x)
                elif ft["ankle"] is not None:
                    fcx = ft["ankle"].x
                else:
                    continue

                ref_x: Optional[float] = None
                oft = fp_s.pose.get_foot_points(other_side, min_score=min_kpt_conf)
                opts = [p for p in (oft["heel"], oft["toe"]) if p is not None]
                if len(opts) == 2:
                    ref_x = 0.5 * (opts[0].x + opts[1].x)
                elif oft["ankle"] is not None:
                    ref_x = oft["ankle"].x
                else:
                    lh = fp_s.pose.get("left_hip", min_kpt_conf)
                    rh = fp_s.pose.get("right_hip", min_kpt_conf)
                    if lh is not None and rh is not None:
                        ref_x = 0.5 * (lh.x + rh.x)
                if ref_x is not None:
                    seg_rel_cxs.append(fcx - ref_x)
            if len(seg_rel_cxs) >= 3:
                smooth = _smooth_3pt_median(seg_rel_cxs)
                drift_px = max(smooth) - min(smooth)
                foot_drift_ratio = drift_px / max(1.0, scale_px)
                foot_moved = foot_drift_ratio > foot_drift_threshold
                if foot_moved and is_on_line:
                    extra_advice = "注意：俯身瞄准期间支撑脚有明显移动或二次调整，建议先踩实进球线再俯身下趴。"

        details: dict[str, Any] = {
            "support_side": side,
            "is_on_line": bool(is_on_line),
            "direction": direction,
            "orientation": orientation,
            "foot_ratio": round(float(foot_ratio), 3) if foot_ratio is not None else None,
            "x_line_at_foot": round(x_line, 1),
            "y_foot": round(y_foot, 1),
            "foot_span_x": [round(foot_min_x, 1), round(foot_max_x, 1)],
            "foot_center_x": round(foot_center_x, 1),
            "signed_edge_offset_px": round(signed_edge_offset_px, 1),
            "center_offset_ratio": round(center_offset_ratio, 4),
            "scale_px": round(scale_px, 1),
            "scale_source": scale_src,
            "cue_line_source": cue_src,
            "cue_line_angle_deg": round(cue_angle_deg, 2),
            "heel": heel_pt,
            "toe": toe_pt,
            "ankle": ankle_pt,
            "window_frame_count": len(window_indices),
            "valid_window_frames": len(used_ms),
            "rep_frame_idx": rep_idx,
            "foot_drift_ratio": round(foot_drift_ratio, 4) if foot_drift_ratio is not None else None,
            "foot_moved": foot_moved,
        }
        if aim_info is not None and "window_time_sec" in aim_info:
            details["window_time_sec"] = aim_info["window_time_sec"]
            details["segment_time_sec"] = aim_info.get("segment_time_sec")
            details["key_time_sec"] = aim_info.get("key_time_sec")
        if extra_advice:
            details["extra_advice"] = extra_advice

        return MetricResult(
            metric_id=self.id,
            name=self.name,
            status=status,
            value=round(edge_offset_ratio, 4),
            unit="scale_ratio",
            confidence=round(overall_conf, 4),
            reason=reason,
            details=details,
        )

    def draw(self, vis: np.ndarray, result: MetricResult, ctx: AnalysisContext) -> np.ndarray:
        fp = ctx.key_perception
        cue_line = fp.cue_line
        h, w = vis.shape[:2]
        thick = max(2, int(round(min(h, w) / 420.0)))

        # 1. Draw cue / potting line (use aggregated line when available so overlay matches metrics)
        d = result.details
        if result.status not in ("skipped", "error") and "x_line_at_foot" in d and "y_foot" in d:
            xl_f = float(d["x_line_at_foot"])
            yf_f = float(d["y_foot"])
            ang_rad = math.radians(float(d.get("cue_line_angle_deg", 0.0)))
            slope = math.tan(ang_rad)
            x_top = int(round(xl_f + slope * (0.0 - yf_f)))
            x_bot = int(round(xl_f + slope * (float(h) - yf_f)))
            _draw_dashed_line(vis, (x_top, 0), (x_bot, h), (0, 240, 255), thickness=thick, dash=thick * 8, gap=thick * 5)
        elif cue_line is not None:
            p1 = (int(round(cue_line.x1)), int(round(cue_line.y1)))
            p2 = (int(round(cue_line.x2)), int(round(cue_line.y2)))
            _draw_dashed_line(vis, p1, p2, (0, 240, 255), thickness=thick, dash=thick * 8, gap=thick * 5)

        if cue_line is not None:
            anchor = cue_line.meta.get("anchor")
            if anchor:
                cv2.circle(vis, (int(round(anchor[0])), int(round(anchor[1]))), thick * 3, (0, 255, 120), -1, cv2.LINE_AA)
            butt = cue_line.meta.get("butt_circle")
            if butt:
                cv2.circle(vis, (int(round(butt[0])), int(round(butt[1]))), max(4, int(round(butt[2]))), (255, 255, 0), max(1, thick - 1), cv2.LINE_AA)

        if result.status in ("skipped", "error"):
            return vis

        d = result.details
        is_on = bool(d.get("is_on_line", False))
        if result.status == "low_conf":
            color = (0, 180, 255)   # orange
        elif is_on:
            color = (60, 220, 80)   # green
        else:
            color = (50, 70, 245)   # red

        fx1, fx2 = d["foot_span_x"]
        yf = int(round(d["y_foot"]))
        xl = int(round(d["x_line_at_foot"]))
        band_h = max(10, int(round(min(h, w) * 0.018)))

        # 2. Semi-transparent foot span bar
        overlay = vis.copy()
        cv2.rectangle(overlay, (int(round(fx1)), yf - band_h), (int(round(fx2)), yf + band_h), color, -1)
        cv2.addWeighted(overlay, 0.30, vis, 0.70, 0, vis)
        cv2.rectangle(vis, (int(round(fx1)), yf - band_h), (int(round(fx2)), yf + band_h), color, thick, cv2.LINE_AA)

        # 3. Foot keypoints & connecting segments
        pts = {}
        for k in ("ankle", "heel", "toe"):
            v = d.get(k)
            if v is not None:
                pts[k] = (int(round(v[0])), int(round(v[1])))
        if "heel" in pts and "toe" in pts:
            cv2.line(vis, pts["heel"], pts["toe"], (255, 255, 255), thick, cv2.LINE_AA)
        if "ankle" in pts and "heel" in pts:
            cv2.line(vis, pts["ankle"], pts["heel"], (220, 220, 220), max(1, thick - 1), cv2.LINE_AA)
        if "ankle" in pts and "toe" in pts:
            cv2.line(vis, pts["ankle"], pts["toe"], (220, 220, 220), max(1, thick - 1), cv2.LINE_AA)
        for k, pt in pts.items():
            c = (255, 160, 40) if k == "heel" else ((255, 80, 220) if k == "toe" else (255, 255, 255))
            cv2.circle(vis, pt, thick * 2 + 2, c, -1, cv2.LINE_AA)

        # 4. Line intersection marker and offset arrow
        cv2.circle(vis, (xl, yf), thick * 3 + 1, (0, 240, 255), -1, cv2.LINE_AA)
        if not is_on:
            nearest_x = int(round(fx1 if xl < fx1 else fx2))
            cv2.arrowedLine(vis, (nearest_x, yf), (xl, yf), (50, 70, 245), thick + 1, cv2.LINE_AA, tipLength=0.25)

        return vis
