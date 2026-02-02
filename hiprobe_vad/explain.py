from __future__ import annotations

from typing import Dict, List

import numpy as np

from .models.base import BackendBase


def describe_segments(
    backend: BackendBase,
    segments: List[np.ndarray],
    prompt: str,
) -> List[str]:
    descriptions: List[str] = []
    for segment in segments:
        desc = backend.generate_description(segment, prompt)
        descriptions.append(desc)
    return descriptions
