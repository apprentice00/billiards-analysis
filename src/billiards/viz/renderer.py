"""Compose optional pose skeleton, per-metric overlays, and a clean HUD summary box."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from billiards.core.registry import create_metric
from billiards.core.schema import AnalysisContext, AnalysisReport, PoseResult

SKELETON_EDGES = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"),
    ("left_heel", "left_big_toe"),
    ("left_heel", "left_foot_index"),
    ("right_ankle", "right_heel"),
    ("right_heel", "right_big_toe"),
    ("right_heel", "right_foot_index"),
]


def draw_pose_skeleton(vis: np.ndarray, pose: PoseResult, min_score: float = 0.2) -> np.ndarray:
    h, w = vis.shape[:2]
    t = max(1, int(round(min(h, w) / 540.0)))
    for a, b in SKELETON_EDGES:
        ka = pose.get(a, min_score)
        kb = pose.get(b, min_score)
        if ka is not None and kb is not None:
            cv2.line(vis, (int(round(ka.x)), int(round(ka.y))), (int(round(kb.x)), int(round(kb.y))), (180, 220, 255), t, cv2.LINE_AA)
    for kp in pose.keypoints.values():
        if kp.is_valid(min_score):
            cv2.circle(vis, (int(round(kp.x)), int(round(kp.y))), t + 2, (255, 200, 80), -1, cv2.LINE_AA)
    return vis


def render_report(
    frame: np.ndarray,
    report: AnalysisReport,
    ctx: AnalysisContext,
    layers: str | list[str] = "all",
    draw_pose: bool = False,
) -> np.ndarray:
    vis = frame.copy()
    if draw_pose and ctx.key_perception.pose is not None:
        vis = draw_pose_skeleton(vis, ctx.key_perception.pose)

    selected = list(report.metrics.keys()) if layers == "all" else [m for m in layers if m in report.metrics]
    for mid in selected:
        metric = create_metric(mid)
        vis = metric.draw(vis, report.metrics[mid], ctx)

    # Compact HUD card (ASCII-safe for universal OpenCV font rendering; JSON/CSV hold full Chinese)
    h, w = vis.shape[:2]
    font_scale = max(0.50, min(0.85, w / 1500.0))
    thick = max(1, int(round(font_scale * 2.4)))
    line_h = int(round(30 * (font_scale / 0.65)))

    header = f"{report.meta.sample_id} | view={report.meta.view} | hand={report.handedness}"
    aim_ev = report.events.get("aim_window") if isinstance(report.events, dict) else None
    if isinstance(aim_ev, dict) and aim_ev.get("mode") == "sequence" and aim_ev.get("window_time_sec"):
        wt = aim_ev["window_time_sec"]
        wf = len(aim_ev.get("window_indices", []))
        header += f" | aim={wt[0]:.1f}-{wt[1]:.1f}s ({wf}f)"

    lines: list[tuple[str, tuple[int, int, int]]] = [
        (header, (0, 240, 255))
    ]
    for mid, m in report.metrics.items():
        if m.status in ("skipped", "error"):
            tag = "NOT_AIMING" if m.details.get("aim_gate_rejected") else m.status.upper()
            lines.append((f"{mid}: {tag}", (160, 160, 160)))
        else:
            extra = ""
            if mid == "m6_foot_align":
                on_txt = "ON-LINE" if m.details.get("is_on_line") else m.details.get("direction", "OFF").upper()
                fr = m.details.get("foot_ratio")
                fr_txt = f" pos={fr:.2f}" if fr is not None else ""
                mv_txt = " MOVED" if m.details.get("foot_moved") else ""
                extra = f" [{on_txt}{fr_txt}{mv_txt}]"
            val_txt = f"{m.value:.3f}" if m.value is not None else "-"
            grade_txt = f" ({m.grade})" if m.grade else ""
            c = (80, 235, 100) if m.grade == "excellent" else ((0, 200, 255) if m.grade == "good" else (80, 100, 255))
            if m.status == "low_conf":
                grade_txt += " LOW_CONF"
            lines.append((f"{mid}: {val_txt}{extra}{grade_txt} c={m.confidence:.2f}", c))

    max_tw = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)[0][0] for txt, _ in lines)
    pad = 14
    box_w = min(w - 20, max_tw + pad * 2)
    box_h = len(lines) * line_h + pad * 2

    overlay = vis.copy()
    cv2.rectangle(overlay, (12, 12), (12 + box_w, 12 + box_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)
    cv2.rectangle(vis, (12, 12), (12 + box_w, 12 + box_h), (90, 90, 90), 1)

    for i, (txt, col) in enumerate(lines):
        y = 12 + pad + (i + 1) * line_h - 6
        cv2.putText(vis, txt, (12 + pad, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, thick, cv2.LINE_AA)

    return vis
