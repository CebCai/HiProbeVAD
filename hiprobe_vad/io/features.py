from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np


def save_feature_record(path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(record, f)


def load_feature_records(folder: str) -> List[Dict]:
    folder = Path(folder)
    files = sorted(folder.glob("*.pkl"))
    index = folder / "features.json"
    if not files or not index.is_file():
        raise ValueError("Missing or incomplete feature set. Run hiprobe-extract in a fresh directory.")
    expected = json.loads(index.read_text(encoding="utf-8"))
    if [f.name for f in files] != expected["files"]:
        raise ValueError("Missing or unexpected feature files")
    records: List[Dict] = []
    for file in files:
        with open(file, "rb") as f:
            record = pickle.load(f)
        name = f"{Path(record['video']).stem}_seg{record['segment_index']}.pkl"
        if name != file.name or record["layer_ids"] != expected["layers"]:
            raise ValueError(f"Unexpected video or layers in {file}")
        records.append(record)
    return records


def stack_layer_features(records: Iterable[Dict]) -> tuple[Dict[int, np.ndarray], np.ndarray]:
    by_layer: Dict[int, List[np.ndarray]] = {}
    labels: List[int] = []
    for record in records:
        hidden_states = record["hidden_state"]
        label = record["label"]
        labels.append(label)
        ids = record.get("layer_ids", range(len(hidden_states)))
        if (len(ids) != len(hidden_states) or len(set(ids)) != len(ids)
                or not ids or (by_layer and set(ids) != set(by_layer))):
            raise ValueError("Inconsistent layer IDs in extracted features")
        for layer_id, vec in zip(ids, hidden_states):
            by_layer.setdefault(layer_id, []).append(np.array(vec, dtype=np.float32))
    return {layer: np.stack(v, axis=0) for layer, v in by_layer.items()}, np.array(labels)
