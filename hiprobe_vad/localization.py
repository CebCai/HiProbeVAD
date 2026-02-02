from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class TemporalSegment:
    start_time: float
    end_time: float
    score: float
    start_index: int
    end_index: int


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    if size <= 0 or size % 2 == 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Expected a positive odd kernel size and positive sigma")
    half = size // 2
    x = np.linspace(-half, half, size)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel


def smooth_probs(probs: np.ndarray, kernel_size: int, sigma: float) -> np.ndarray:
    if len(probs) == 0:
        return probs
    kernel = gaussian_kernel(kernel_size, sigma)
    offset = len(kernel) // 2
    return np.convolve(probs, kernel, mode="full")[offset:offset + len(probs)]


def adaptive_threshold(mean: float, std: float, kappa: float) -> float:
    return float(mean + kappa * std)


def localize_segments(
    probs: np.ndarray,
    fps: float,
    segment_frames: int,
    threshold: float,
    min_duration: float = 0.0,
    total_frames: int | None = None,
) -> List[TemporalSegment]:
    segments: List[TemporalSegment] = []
    above = probs > threshold
    if len(probs) == 0:
        return segments

    start_idx = None
    for idx, is_above in enumerate(above):
        if is_above and start_idx is None:
            start_idx = idx
        if (not is_above or idx == len(above) - 1) and start_idx is not None:
            end_idx = idx if not is_above else idx + 1
            start_time = start_idx * segment_frames / fps
            stop = end_idx * segment_frames
            end_time = (stop if total_frames is None else min(stop, total_frames)) / fps
            if end_time - start_time >= min_duration:
                score = float(np.max(probs[start_idx:end_idx]))
                segments.append(
                    TemporalSegment(
                        start_time=start_time,
                        end_time=end_time,
                        score=score,
                        start_index=start_idx,
                        end_index=end_idx,
                    )
                )
            start_idx = None

    return segments
