from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from joblib import dump, load
from sklearn.linear_model import LogisticRegression

from .config.schema import ScorerConfig


@dataclass
class ScorerStats:
    mean: float
    std: float


def train_logistic_regression(
    features: np.ndarray,
    labels: np.ndarray,
    config: ScorerConfig,
) -> Tuple[LogisticRegression, ScorerStats]:
    model = LogisticRegression(
        max_iter=config.max_iter,
        solver=config.solver,
        C=config.C,
        class_weight=config.class_weight,
    )
    model.fit(features, labels)
    probs = model.predict_proba(features)[:, 1]
    stats = ScorerStats(mean=float(np.mean(probs)), std=float(np.std(probs)))
    return model, stats


def save_model(model: LogisticRegression, path: str) -> None:
    dump(model, path)


def load_model(path: str) -> LogisticRegression:
    return load(path)


def score_features(model: LogisticRegression, features: np.ndarray) -> np.ndarray:
    return model.predict_proba(features)[:, 1]
