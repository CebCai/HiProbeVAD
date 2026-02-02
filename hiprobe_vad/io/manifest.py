from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def _read_jsonl(path: Path) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _read_csv(path: Path) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def load_manifest(path: str) -> List[Dict[str, str]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {p}")
    if p.suffix.lower() == ".jsonl":
        return list(_read_jsonl(p))
    if p.suffix.lower() == ".csv":
        return list(_read_csv(p))
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
        raise ValueError("JSON manifest must be a list of records")
    raise ValueError(f"Unsupported manifest format: {p.suffix}")
