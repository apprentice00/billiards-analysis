"""Evaluate a metric plugin against a ground-truth labels.json dataset and export badcases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from billiards.core import BilliardsPipeline, load_config
from billiards.core.config import set_dotted
from billiards.io import imwrite_unicode, load_image
from billiards.viz import render_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a metric plugin on labeled images")
    parser.add_argument("--metric", default="m6_foot_align", help="Metric ID to evaluate")
    parser.add_argument("--dataset", default=str(ROOT / "datasets/m6_foot_align"), help="Dataset dir with images/ and labels.json")
    parser.add_argument("--labels", default=None, help="Optional override path to labels.json")
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--cue-backend", default=None, help="e.g. wrist_butt or mock_gt")
    parser.add_argument("--output", default=str(ROOT / "output_eval/m6"))
    args = parser.parse_args()

    ds_dir = Path(args.dataset)
    img_dir = ds_dir / "images"
    labels_path = Path(args.labels) if args.labels else ds_dir / "labels.json"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path} (see labels.example.json)")

    with open(labels_path, "r", encoding="utf-8") as fp:
        labels = json.load(fp)

    cfg = load_config(args.config)
    set_dotted(cfg, "metrics.enabled", [args.metric])
    set_dotted(cfg, "viz.draw_pose", True)
    if args.cue_backend:
        set_dotted(cfg, "perception.cue_line.backend", args.cue_backend)
        set_dotted(cfg, "perception.cue_line.gt_file", str(labels_path))

    pipeline = BilliardsPipeline(cfg)
    out_dir = Path(args.output)
    bad_dir = out_dir / "badcases"
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    correct = 0
    skipped = 0
    cue_errs_px: list[float] = []
    badcases = []

    for filename, gt in labels.items():
        if not isinstance(gt, dict):
            continue
        img_path = img_dir / filename
        if not img_path.exists():
            print(f"[WARN] Missing image: {img_path}")
            continue
        total += 1
        ctx = load_image(img_path, cfg)
        report, ctx = pipeline.run(ctx)
        res = report.metrics[args.metric]

        if res.status in ("skipped", "error"):
            skipped += 1
            badcases.append({"file": filename, "reason": f"status={res.status}: {res.reason}"})
            vis = render_report(ctx.key_frame, report, ctx, draw_pose=True)
            imwrite_unicode(bad_dir / filename, vis)
            continue

        # Optional cue-line x error at foot height if gt provides cue_x0
        if "cue_x0" in gt and gt["cue_x0"] is not None and "x_line_at_foot" in res.details:
            cue_errs_px.append(abs(float(res.details["x_line_at_foot"]) - float(gt["cue_x0"])))

        gt_on = gt.get("is_on_line")
        pred_on = res.details.get("is_on_line")
        if gt_on is not None:
            if bool(pred_on) == bool(gt_on):
                correct += 1
            else:
                badcases.append({
                    "file": filename,
                    "gt_is_on_line": bool(gt_on),
                    "pred_is_on_line": bool(pred_on),
                    "pred_value": res.value,
                    "direction": res.details.get("direction"),
                    "foot_ratio": res.details.get("foot_ratio"),
                })
                vis = render_report(ctx.key_frame, report, ctx, draw_pose=True)
                imwrite_unicode(bad_dir / filename, vis)

    evaluated = total - skipped
    acc = (correct / evaluated) if evaluated > 0 else 0.0
    summary = {
        "metric": args.metric,
        "total": total,
        "evaluated": evaluated,
        "skipped": skipped,
        "correct_on_line": correct,
        "accuracy_on_line": round(acc, 4),
        "cue_x_mae_px": round(float(np.mean(cue_errs_px)), 2) if cue_errs_px else None,
        "num_badcases": len(badcases),
        "badcases": badcases,
    }
    with open(out_dir / "eval_report.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in summary.items() if k != "badcases"}, ensure_ascii=False, indent=2))
    if badcases:
        print(f"Exported {len(badcases)} badcase visualization(s) to: {bad_dir}")


if __name__ == "__main__":
    main()
