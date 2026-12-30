"""Shortcut CLI for debugging a single metric plugin in isolation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_analyze


def main() -> None:
    argv = list(sys.argv[1:])
    if "--metric" in argv:
        idx = argv.index("--metric")
        argv[idx] = "--metrics"
    elif "--metrics" not in argv:
        argv = ["--metrics", "m6_foot_align", *argv]
    sys.argv = [sys.argv[0], *argv]
    run_analyze.main()


if __name__ == "__main__":
    main()
