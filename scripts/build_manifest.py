#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv"}


def gather_videos(root: Path) -> list[str]:
    paths = []
    for path in root.rglob("*"):
        if path.suffix.lower() in ALLOWED_EXT:
            paths.append(path)
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a JSONL manifest from folders.")
    parser.add_argument("--video-root", required=True, help="Root directory for videos")
    parser.add_argument("--normal", required=True, help="Subdir containing normal videos")
    parser.add_argument("--anomaly", required=True, help="Subdir containing anomaly videos")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    args = parser.parse_args()

    root = Path(args.video_root)
    normal_dir = root / args.normal
    anomaly_dir = root / args.anomaly

    records = []
    for path in gather_videos(normal_dir):
        records.append({"video": str(path.relative_to(root)), "label": "N"})
    for path in gather_videos(anomaly_dir):
        records.append({"video": str(path.relative_to(root)), "label": "A"})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
