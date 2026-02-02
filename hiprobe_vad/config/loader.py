from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict

import yaml

from .schema import (
    DataConfig,
    DLSPConfig,
    ExperimentConfig,
    LocalizationConfig,
    ModelConfig,
    OutputConfig,
    ScorerConfig,
)


def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge_dict(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    base = asdict(ExperimentConfig())
    merged = _merge_dict(base, data)
    return ExperimentConfig(
        model=ModelConfig(**merged.get("model", {})),
        data=DataConfig(**merged.get("data", {})),
        dlsp=DLSPConfig(**merged.get("dlsp", {})),
        scorer=ScorerConfig(**merged.get("scorer", {})),
        localization=LocalizationConfig(**merged.get("localization", {})),
        output=OutputConfig(**merged.get("output", {})),
        extra=merged.get("extra", {}),
    )
