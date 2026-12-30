"""Map numeric MetricResult values into grades and advice based on thresholds.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from billiards.core.config import load_yaml
from billiards.core.schema import MetricResult


class Grader:
    def __init__(self, rules_map: dict[str, Any]) -> None:
        self.rules_map = rules_map or {}

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Grader":
        return cls(load_yaml(path))

    def grade(self, result: MetricResult) -> MetricResult:
        if result.status in ("skipped", "error") or result.value is None:
            return result
        cfg = self.rules_map.get(result.metric_id)
        if not isinstance(cfg, dict):
            return result

        direction = cfg.get("direction", "lower_is_better")
        rules = cfg.get("rules", [])
        val = float(result.value)

        for rule in rules:
            matched = False
            if direction == "lower_is_better" and "max_value" in rule:
                matched = val <= float(rule["max_value"])
            elif direction == "higher_is_better" and "min_value" in rule:
                matched = val >= float(rule["min_value"])
            elif "min_value" in rule and "max_value" in rule:
                matched = float(rule["min_value"]) <= val <= float(rule["max_value"])
            if matched:
                result.grade = str(rule.get("grade", ""))
                result.grade_label = str(rule.get("label", ""))
                base_advice = str(rule.get("advice", ""))
                extra_advice = str(result.details.get("extra_advice", "")).strip()
                result.advice = f"{base_advice} {extra_advice}".strip() if extra_advice else base_advice
                break
        return result
