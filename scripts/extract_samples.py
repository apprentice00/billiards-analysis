"""Extract clean aiming-phase frames from videos for single-image M6 testing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from billiards.io import imwrite_unicode, iter_inputs
from billiards.io.loader import VIDEO_EXTS


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract clean frames from videos")
    parser.add_argument("--input", default=str(ROOT / "C后面"), help="Video file or directory")
    parser.add_argument("--output", default=str(ROOT / "datasets/m6_foot_align/images"), help="Output image dir")
    parser.add_argument("--ratio", type=float, default=0.45, help="Relative frame position in [0, 1] (default aiming phase 0.45)")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for vp in iter_inputs(args.input, include_videos=True):
        if vp.suffix.lower() not in VIDEO_EXTS:
            continue
        cap = cv2.VideoCapture(str(vp))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx = max(0, min(total - 1, int(total * args.ratio))) if total > 0 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            dst = out_dir / f"{vp.stem}_aim.jpg"
            imwrite_unicode(dst, frame)
            count += 1
            print(f"Saved {dst.name} (frame {idx}/{total})")
    print(f"Extracted {count} frame(s) to {out_dir}")


if __name__ == "__main__":
    main()
