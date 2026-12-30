"""Export single-sample JSON reports and batch CSV/JSON summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from billiards.core.schema import AnalysisReport


def export_report_json(report: AnalysisReport, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fp:
        json.dump(report.to_dict(), fp, ensure_ascii=False, indent=2)


def flatten_report(report: AnalysisReport) -> dict[str, Any]:
    row: dict[str, Any] = {
        "sample_id": report.meta.sample_id,
        "view": report.meta.view,
        "handedness": report.handedness,
        "width": report.meta.width,
        "height": report.meta.height,
    }
    for mid, m in report.metrics.items():
        row[f"{mid}__status"] = m.status
        row[f"{mid}__value"] = m.value
        row[f"{mid}__grade"] = m.grade
        row[f"{mid}__conf"] = round(m.confidence, 3)
        if "is_on_line" in m.details:
            row[f"{mid}__is_on_line"] = m.details["is_on_line"]
        if "foot_ratio" in m.details:
            row[f"{mid}__foot_ratio"] = m.details["foot_ratio"]
        if "direction" in m.details:
            row[f"{mid}__direction"] = m.details["direction"]
        if "window_time_sec" in m.details:
            wt = m.details["window_time_sec"]
            row[f"{mid}__aim_window_sec"] = f"{wt[0]}-{wt[1]}"
        if "valid_window_frames" in m.details:
            row[f"{mid}__window_frames"] = m.details["valid_window_frames"]
        if "foot_drift_ratio" in m.details and m.details["foot_drift_ratio"] is not None:
            row[f"{mid}__foot_drift"] = m.details["foot_drift_ratio"]
            row[f"{mid}__foot_moved"] = m.details.get("foot_moved", False)
    return row


def export_batch_summary(reports: list[AnalysisReport], out_dir: str | Path, save_csv: bool = True, save_json: bool = True) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    if save_json:
        with open(d / "summary.json", "w", encoding="utf-8") as fp:
            json.dump([r.to_dict() for r in reports], fp, ensure_ascii=False, indent=2)
    if save_csv and reports:
        rows = [flatten_report(r) for r in reports]
        fieldnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(d / "summary.csv", "w", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
