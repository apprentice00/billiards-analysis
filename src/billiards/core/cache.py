"""Disk cache for expensive perception outputs (pose, cue_line, events, etc.)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

from .schema import Line2D, PoseResult, ScaleResult, SampleMeta


def _serialize_item(capability: str, item: Any) -> Any:
    if item is None:
        return None
    if hasattr(item, "to_dict"):
        return item.to_dict()
    return item


def _deserialize_item(capability: str, data: Any) -> Any:
    if data is None:
        return None
    if capability == "pose":
        return PoseResult.from_dict(data)
    if capability == "cue_line":
        return Line2D.from_dict(data)
    if capability == "scale":
        return ScaleResult.from_dict(data)
    return data


class PerceptionCache:
    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.enabled = enabled
        self.cache_dir = Path(cache_dir)
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _file_path(self, meta: SampleMeta, capability: str, backend: str, params: dict[str, Any]) -> Path:
        stat_sig = ""
        if meta.path and os.path.exists(meta.path):
            st = os.stat(meta.path)
            stat_sig = f"{st.st_size}:{int(st.st_mtime)}"
        payload = {
            "sample_id": meta.sample_id,
            "stat": stat_sig,
            "frame_idx": meta.frame_idx,
            "num_frames": meta.num_frames,
            "sample_step": meta.sample_step,
            "fps": round(float(meta.fps), 3),
            "capability": capability,
            "backend": backend,
            "params": params,
        }
        digest = hashlib.sha1(json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]
        safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in meta.sample_id)[:40]
        return self.cache_dir / f"{safe_id}__{capability}__{backend}__{digest}.json"

    def load(self, meta: SampleMeta, capability: str, backend: str, params: dict[str, Any]) -> Optional[list[Any]]:
        if not self.enabled:
            return None
        fp = self._file_path(meta, capability, backend, params)
        if not fp.exists():
            return None
        try:
            with open(fp, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return [_deserialize_item(capability, item) for item in raw]
        except Exception:
            return None

    def save(self, meta: SampleMeta, capability: str, backend: str, params: dict[str, Any], values: list[Any]) -> None:
        if not self.enabled:
            return
        fp = self._file_path(meta, capability, backend, params)
        try:
            fp.parent.mkdir(parents=True, exist_ok=True)
            raw = [_serialize_item(capability, v) for v in values]
            with open(fp, "w", encoding="utf-8") as f:
                json.dump(raw, f, ensure_ascii=False)
        except Exception:
            pass
