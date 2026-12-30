"""Placeholder hit-event perceptor for future sequence-based metrics (M2/M3/M5/M7/M8/M9)."""

from __future__ import annotations

from billiards.core.registry import register_perceptor
from billiards.core.schema import AnalysisContext
from billiards.perception.base import BasePerceptor


@register_perceptor("hit_event", "manual")
class ManualHitEventPerceptor(BasePerceptor):
    requires = ()
    scope = "sequence"
    cacheable = False

    def run_sequence(self, ctx: AnalysisContext) -> None:
        idx = int(self.params.get("hit_frame", len(ctx.frames) // 2))
        idx = max(0, min(len(ctx.frames) - 1, idx))
        ctx.events["hit_frame"] = idx
