"""Dependency-resolving analysis pipeline that coordinates perception, metrics, and grading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from billiards.scoring.grader import Grader

from .cache import PerceptionCache
from .config import load_config
from .registry import autodiscover, create_metric, create_perceptor
from .schema import AnalysisContext, AnalysisReport, MetricResult


class BilliardsPipeline:
    def __init__(self, config: dict[str, Any]) -> None:
        autodiscover()
        self.config = config
        cache_cfg = config.get("cache", {})
        self.cache = PerceptionCache(
            cache_dir=cache_cfg.get("dir", ".cache/perception"),
            enabled=bool(cache_cfg.get("enabled", True)),
        )
        self._perceptors: dict[str, Any] = {}
        self._metrics: dict[str, Any] = {}

        thresh_path = config.get("metrics", {}).get("thresholds_file")
        if thresh_path:
            p = Path(thresh_path)
            if not p.is_absolute():
                cfg_dir = Path(config.get("_config_dir", "."))
                candidate = cfg_dir.parent / p
                if candidate.exists():
                    p = candidate
            self.grader = Grader.from_yaml(p) if p.exists() else Grader({})
        else:
            self.grader = Grader({})

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/default.yaml", overrides: Optional[dict[str, Any]] = None) -> "BilliardsPipeline":
        return cls(load_config(path, overrides=overrides))

    def _get_perceptor(self, capability: str) -> Any:
        if capability not in self._perceptors:
            p_cfg = dict(self.config.get("perception", {}).get(capability, {}))
            backend = p_cfg.pop("backend", None)
            if not backend:
                raise ValueError(f"Missing 'backend' in config under perception.{capability}")
            self._perceptors[capability] = create_perceptor(capability, backend, p_cfg)
        return self._perceptors[capability]

    def _get_metric(self, metric_id: str) -> Any:
        if metric_id not in self._metrics:
            self._metrics[metric_id] = create_metric(metric_id)
        return self._metrics[metric_id]

    def _resolve_perception_order(self, required_caps: list[str]) -> list[str]:
        """Topologically sort required perception capabilities (including transitive requires)."""
        order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(cap: str) -> None:
            if cap in visited:
                return
            if cap in visiting:
                raise RuntimeError(f"Cyclic perception dependency detected at '{cap}'")
            visiting.add(cap)
            perceptor = self._get_perceptor(cap)
            for dep in getattr(perceptor, "requires", ()):
                visit(dep)
            visiting.remove(cap)
            visited.add(cap)
            order.append(cap)

        for cap in required_caps:
            visit(cap)
        return order

    def _resolve_handedness(self, ctx: AnalysisContext) -> str:
        pref = str(self.config.get("handedness", "auto")).lower()
        if pref in ("right", "left"):
            return pref
        aim_info = ctx.events.get("aim_window")
        indices = aim_info.get("window_indices") if isinstance(aim_info, dict) else None
        target_fps = (
            [ctx.perceptions[i] for i in indices if 0 <= i < len(ctx.perceptions)]
            if indices
            else ctx.perceptions
        )
        votes = {"right": 0, "left": 0}
        for fp in target_fps:
            if fp.pose is not None and fp.pose.handedness in votes:
                votes[fp.pose.handedness] += 1
        if votes["right"] == 0 and votes["left"] == 0 and target_fps is not ctx.perceptions:
            for fp in ctx.perceptions:
                if fp.pose is not None and fp.pose.handedness in votes:
                    votes[fp.pose.handedness] += 1
        if votes["left"] > votes["right"]:
            return "left"
        return "right"

    def run(self, ctx: AnalysisContext, enabled_metrics: Optional[list[str]] = None) -> tuple[AnalysisReport, AnalysisContext]:
        metric_ids = enabled_metrics if enabled_metrics is not None else list(self.config.get("metrics", {}).get("enabled", []))
        view = str(self.config.get("view", ctx.meta.view or "rear")).lower()
        ctx.meta.view = view

        report = AnalysisReport(meta=ctx.meta, handedness=ctx.handedness)
        active_metrics: list[Any] = []
        required_caps: list[str] = []

        # If caller explicitly requests pose overlay, ensure pose runs too.
        if self.config.get("viz", {}).get("draw_pose", False):
            required_caps.append("pose")

        for mid in metric_ids:
            metric = self._get_metric(mid)
            supported_views = getattr(metric, "supported_views", ("rear",))
            if supported_views and "*" not in supported_views and view not in supported_views:
                report.metrics[mid] = MetricResult(
                    metric_id=mid,
                    name=metric.name,
                    status="skipped",
                    reason=f"View '{view}' not supported (supported: {list(supported_views)})",
                )
                continue
            if metric.mode == "sequence" and len(ctx.frames) < 2:
                report.metrics[mid] = MetricResult(
                    metric_id=mid,
                    name=metric.name,
                    status="skipped",
                    reason="Requires a multi-frame video sequence, got single frame.",
                )
                continue
            active_metrics.append(metric)
            for cap in metric.requires:
                if cap not in required_caps:
                    required_caps.append(cap)

        # Run only required perception modules in topological order.
        cap_order = self._resolve_perception_order(required_caps)
        for cap in cap_order:
            perceptor = self._get_perceptor(cap)
            cacheable = bool(getattr(perceptor, "cacheable", True))
            if perceptor.scope == "sequence":
                perceptor.run_sequence(ctx)
                if cap == "aim_window":
                    ctx.handedness = self._resolve_handedness(ctx)
                continue

            cached = self.cache.load(ctx.meta, cap, perceptor.backend, perceptor.params) if cacheable else None
            if cached is not None and len(cached) == len(ctx.frames):
                for i, val in enumerate(cached):
                    ctx.perceptions[i].set_capability(cap, val)
            else:
                # Resolve handedness right after pose runs if needed by downstream perceptors (e.g. cue_line).
                if cap != "pose":
                    ctx.handedness = self._resolve_handedness(ctx)
                values: list[Any] = []
                for i, frame in enumerate(ctx.frames):
                    val = perceptor.run_frame(frame, ctx.perceptions[i], ctx, i)
                    ctx.perceptions[i].set_capability(cap, val)
                    values.append(val)
                if cacheable:
                    self.cache.save(ctx.meta, cap, perceptor.backend, perceptor.params, values)

            if cap == "pose":
                ctx.handedness = self._resolve_handedness(ctx)

        report.handedness = ctx.handedness
        report.events = dict(ctx.events)

        # Run active metrics independently; isolate errors per metric.
        for metric in active_metrics:
            try:
                res = metric.compute(ctx)
                res = self.grader.grade(res)
            except Exception as exc:
                res = MetricResult(
                    metric_id=metric.id,
                    name=metric.name,
                    status="error",
                    reason=f"{type(exc).__name__}: {exc}",
                )
            report.metrics[metric.id] = res

        return report, ctx
