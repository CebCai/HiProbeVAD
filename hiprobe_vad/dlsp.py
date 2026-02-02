from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class DLSPResult:
    kl_divergence: List[float]
    ldr: List[float]
    entropy: List[float]
    norm_kl: List[float]
    norm_ldr: List[float]
    norm_entropy: List[float]
    saliency: List[float]
    optimal_layer: int


def _zscore(values: np.ndarray) -> np.ndarray:
    mean = values.mean()
    std = values.std() + 1e-12
    return (values - mean) / std


def _kl_divergence_gaussian(pos: np.ndarray, neg: np.ndarray) -> float:
    pos_mean = pos.mean(axis=0)
    pos_std = pos.std(axis=0) + 1e-10
    neg_mean = neg.mean(axis=0)
    neg_std = neg.std(axis=0) + 1e-10
    kl = np.log((neg_std ** 2) / (pos_std ** 2))
    kl += (pos_std ** 2 + (pos_mean - neg_mean) ** 2) / (neg_std ** 2)
    kl -= 1.0
    kl *= 0.5
    return float(np.mean(kl))


def _ldr(pos: np.ndarray, neg: np.ndarray) -> float:
    pos_mean = pos.mean(axis=0)
    neg_mean = neg.mean(axis=0)
    pos_var = pos.var(axis=0)
    neg_var = neg.var(axis=0)
    numerator = (pos_mean - neg_mean) ** 2
    denom = pos_var + neg_var + 1e-10
    return float(np.mean(numerator / denom))


def _entropy(data: np.ndarray, num_bins: int) -> float:
    feature_dim = data.shape[1]
    entropies = []
    for dim in range(feature_dim):
        hist, _ = np.histogram(data[:, dim], bins=num_bins, density=True)
        hist = hist + 1e-10
        hist = hist / hist.sum()
        ent = -np.sum(hist * np.log2(hist))
        entropies.append(ent)
    return float(np.mean(entropies))


def compute_dlsp(features_by_layer: Dict[int, np.ndarray], labels: np.ndarray, num_bins: int) -> DLSPResult:
    layers = sorted(features_by_layer.keys())
    kl_vals: List[float] = []
    ldr_vals: List[float] = []
    ent_vals: List[float] = []

    for layer in layers:
        feats = features_by_layer[layer]
        pos = feats[labels == 0]
        neg = feats[labels == 1]
        if len(pos) == 0 or len(neg) == 0:
            raise ValueError("DLSP requires both normal and anomaly samples")
        kl_vals.append(_kl_divergence_gaussian(pos, neg))
        ldr_vals.append(_ldr(pos, neg))
        ent_vals.append(_entropy(feats, num_bins=num_bins))

    kl_arr = np.array(kl_vals)
    ldr_arr = np.array(ldr_vals)
    ent_arr = np.array(ent_vals)

    norm_kl = _zscore(kl_arr)
    norm_ldr = _zscore(ldr_arr)
    norm_ent = _zscore(ent_arr)

    saliency = norm_kl + norm_ldr + norm_ent
    optimal_layer = int(layers[int(np.argmax(saliency))])

    return DLSPResult(
        kl_divergence=kl_arr.tolist(),
        ldr=ldr_arr.tolist(),
        entropy=ent_arr.tolist(),
        norm_kl=norm_kl.tolist(),
        norm_ldr=norm_ldr.tolist(),
        norm_entropy=norm_ent.tolist(),
        saliency=saliency.tolist(),
        optimal_layer=optimal_layer,
    )
