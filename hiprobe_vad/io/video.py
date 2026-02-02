from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np
from decord import VideoReader, cpu


def read_video_segments(
    video_path: str,
    segment_frames: int,
    keyframes: int,
    return_total_frames: bool = False,
) -> Tuple[List[np.ndarray], float] | Tuple[List[np.ndarray], float, int]:
    """Split a video into segments and sample keyframes from each segment.

    Returns:
        segments: list of arrays with shape (keyframes, H, W, C)
        fps: float
    """
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    total_frames = len(vr)
    fps = float(vr.get_avg_fps())

    if not total_frames or not math.isfinite(fps) or fps <= 0 or min(segment_frames, keyframes) <= 0:
        raise ValueError(f"Invalid video or sampling parameters for {video_path}")
    num_segments = max(1, math.ceil(total_frames / segment_frames))
    segments: List[np.ndarray] = []

    for i in range(num_segments):
        start_idx = i * segment_frames
        end_idx = min(start_idx + segment_frames, total_frames)
        if end_idx <= start_idx:
            break
        available = end_idx - start_idx
        if available <= 0:
            continue

        if available < keyframes:
            frame_indices = list(range(start_idx, end_idx))
            while len(frame_indices) < keyframes:
                frame_indices.append(end_idx - 1)
        else:
            frame_indices = (
                np.linspace(start_idx, end_idx - 1, keyframes, dtype=int).tolist()
            )

        frames = vr.get_batch(frame_indices).asnumpy()
        segments.append(frames)

    if return_total_frames:
        return segments, fps, total_frames
    return segments, fps
