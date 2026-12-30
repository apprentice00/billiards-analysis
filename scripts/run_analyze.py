"""Main CLI entry point for analyzing a single image, directory, or video."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from billiards.core import BilliardsPipeline, load_config
from billiards.core.config import set_dotted
from billiards.io import export_batch_summary, export_report_json, imwrite_unicode, iter_inputs, load_sample
from billiards.viz import render_report


def _build_grid(images: list[np.ndarray], cell_w: int = 420, cell_h: int = 746, max_cols: int = 3) -> np.ndarray:
    n = len(images)
    cols = min(max_cols, n)
    rows = math.ceil(n / cols)
    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        r, c = divmod(idx, cols)
        h, w = img.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = c * cell_w + (cell_w - nw) // 2
        oy = r * cell_h + (cell_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Billiards posture & stroke analysis CLI")
    parser.add_argument("--input", required=True, help="Image file, video file, or directory")
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"), help="Path to YAML config")
    parser.add_argument("--output", default=str(ROOT / "output_v2"), help="Output directory")
    parser.add_argument("--metrics", nargs="+", default=None, help="Override enabled metric IDs")
    parser.add_argument("--pose-backend", default=None, help="Override perception.pose.backend (rtmlib | mediapipe)")
    parser.add_argument("--cue-backend", default=None, help="Override perception.cue_line.backend (wrist_butt | mock_gt)")
    parser.add_argument("--gt-file", default=None, help="Override perception.cue_line.gt_file")
    parser.add_argument("--view", default=None, help="Override camera view (rear | side | front)")
    parser.add_argument("--handedness", default=None, choices=["auto", "right", "left"], help="Override player handedness")
    parser.add_argument("--frame-idx", type=int, default=None, help="If input is video, analyze only this frame index")
    parser.add_argument("--sample-fps", type=float, default=None, help="Override video.sample_fps for video inputs")
    parser.add_argument("--draw-pose", action="store_true", help="Overlay full pose skeleton")
    parser.add_argument("--no-cache", action="store_true", help="Disable perception disk cache")
    parser.add_argument("--grid", action="store_true", help="Also save a tiled grid.jpg for multi-sample runs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.metrics is not None:
        set_dotted(cfg, "metrics.enabled", args.metrics)
    if args.pose_backend:
        set_dotted(cfg, "perception.pose.backend", args.pose_backend)
    if args.cue_backend:
        set_dotted(cfg, "perception.cue_line.backend", args.cue_backend)
    if args.gt_file:
        set_dotted(cfg, "perception.cue_line.gt_file", args.gt_file)
    if args.view:
        set_dotted(cfg, "view", args.view)
    if args.handedness:
        set_dotted(cfg, "handedness", args.handedness)
    if args.draw_pose:
        set_dotted(cfg, "viz.draw_pose", True)
    if args.sample_fps is not None:
        set_dotted(cfg, "video.sample_fps", args.sample_fps)
    if args.no_cache:
        set_dotted(cfg, "cache.enabled", False)

    pipeline = BilliardsPipeline(cfg)
    out_dir = Path(args.output)
    vis_dir = out_dir / "vis"
    json_dir = out_dir / "json"

    viz_cfg = cfg.get("viz", {})
    save_img = bool(viz_cfg.get("save_image", True))
    save_json = bool(viz_cfg.get("save_json", True))
    save_csv = bool(viz_cfg.get("save_csv", True))
    layers = viz_cfg.get("layers", "all")
    draw_pose = bool(viz_cfg.get("draw_pose", False))

    inputs = list(iter_inputs(args.input))
    if not inputs:
        print(f"No supported image/video files found at: {args.input}")
        return

    reports = []
    vis_list = []
    for path in inputs:
        ctx = load_sample(path, cfg, frame_idx=args.frame_idx)
        report, ctx = pipeline.run(ctx)
        reports.append(report)

        summary_parts = []
        for mid, m in report.metrics.items():
            if m.status in ("skipped", "error"):
                summary_parts.append(f"{mid}={m.status}({m.reason})")
            else:
                on_str = ""
                if "is_on_line" in m.details:
                    on_str = f" on_line={m.details['is_on_line']} dir={m.details['direction']} pos={m.details['foot_ratio']}"
                    if "window_time_sec" in m.details:
                        wt = m.details["window_time_sec"]
                        on_str += f" aim={wt[0]}-{wt[1]}s({m.details.get('valid_window_frames', 1)}f)"
                    if m.details.get("foot_moved"):
                        on_str += f" moved(drift={m.details.get('foot_drift_ratio')})"
                summary_parts.append(f"{mid}={m.value}{on_str} [{m.grade_label or m.grade}] conf={m.confidence:.2f}")
        print(f"{report.meta.sample_id} (hand={report.handedness}): " + " | ".join(summary_parts))

        if save_json:
            export_report_json(report, json_dir / f"{Path(report.meta.sample_id).stem}.json")
        if save_img:
            vis = render_report(ctx.key_frame, report, ctx, layers=layers, draw_pose=draw_pose)
            imwrite_unicode(vis_dir / f"{Path(report.meta.sample_id).stem}.jpg", vis)
            if args.grid and len(vis_list) < 16:
                vis_list.append(vis)

    export_batch_summary(reports, out_dir, save_csv=save_csv, save_json=save_json)
    if args.grid and len(vis_list) >= 2:
        grid = _build_grid(vis_list)
        imwrite_unicode(out_dir / "grid.jpg", grid)
    print(f"Done ({len(reports)} sample(s)). Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
