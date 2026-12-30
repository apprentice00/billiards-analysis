"""Unified Unicode-safe loader for images, videos, and directories."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np

from billiards.core.schema import AnalysisContext, SampleMeta

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}


def imread_unicode(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    return img


def imwrite_unicode(path: str | Path, img: np.ndarray) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(p))
    return bool(ok)


def load_image(path: str | Path, config: dict[str, Any]) -> AnalysisContext:
    p = Path(path)
    img = imread_unicode(p)
    h, w = img.shape[:2]
    meta = SampleMeta(
        sample_id=p.name,
        path=str(p.resolve()),
        width=w,
        height=h,
        is_video=False,
        num_frames=1,
        view=str(config.get("view", "rear")),
        frame_idx=0,
    )
    return AnalysisContext(meta=meta, config=config, frames=[img], key_frame_idx=0)


def load_video(
    path: str | Path,
    config: dict[str, Any],
    frame_idx: Optional[int] = None,
    max_frames: Optional[int] = None,
    sample_fps: Optional[float] = None,
) -> AnalysisContext:
    p = Path(path)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {p}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frames: list[np.ndarray] = []
    chosen_idx = 0
    step = 1
    effective_fps = source_fps

    if frame_idx is not None:
        chosen_idx = max(0, min(total - 1, frame_idx)) if total > 0 else max(0, frame_idx)
        cap.set(cv2.CAP_PROP_POS_FRAMES, chosen_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise ValueError(f"Failed to read frame {chosen_idx} from {p}")
        frames = [frame]
    else:
        cfg_sample_fps = config.get("video", {}).get("sample_fps", 5.0)
        target_fps = cfg_sample_fps if sample_fps is None else sample_fps
        if target_fps is not None and float(target_fps) > 0 and source_fps > float(target_fps):
            step = max(1, int(round(source_fps / float(target_fps))))
        effective_fps = source_fps / float(step)

        raw_idx = 0
        while True:
            if not cap.grab():
                break
            if raw_idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                frames.append(frame)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            raw_idx += 1
    cap.release()

    if not frames:
        raise ValueError(f"Video contains no readable frames: {p}")
    h, w = frames[0].shape[:2]
    meta = SampleMeta(
        sample_id=p.name if frame_idx is None else f"{p.stem}_f{chosen_idx:04d}",
        path=str(p.resolve()),
        width=w,
        height=h,
        is_video=(frame_idx is None),
        fps=round(effective_fps, 4),
        source_fps=round(source_fps, 4),
        sample_step=step,
        num_frames=len(frames),
        view=str(config.get("view", "rear")),
        frame_idx=chosen_idx,
    )
    return AnalysisContext(meta=meta, config=config, frames=frames, key_frame_idx=0)


def load_sample(
    path: str | Path,
    config: dict[str, Any],
    frame_idx: Optional[int] = None,
    sample_fps: Optional[float] = None,
) -> AnalysisContext:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in IMAGE_EXTS:
        return load_image(p, config)
    if ext in VIDEO_EXTS:
        return load_video(p, config, frame_idx=frame_idx, sample_fps=sample_fps)
    raise ValueError(f"Unsupported input format: {p}")


def iter_inputs(input_path: str | Path, include_videos: bool = True) -> Iterator[Path]:
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")
    if p.is_file():
        yield p
        return
    allowed = IMAGE_EXTS | (VIDEO_EXTS if include_videos else set())
    for entry in sorted(os.listdir(p)):
        child = p / entry
        if child.is_file() and child.suffix.lower() in allowed:
            yield child
