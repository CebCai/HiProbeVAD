from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


class BackendBase(ABC):
    """Base interface for MLLM backends."""

    def __init__(self, device: str = "cuda") -> None:
        self.device = device

    @abstractmethod
    def num_layers(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def extract_hidden_states(
        self,
        frames: np.ndarray,
        layers: Optional[Iterable[int]] = None,
        max_new_tokens: int = 1,
        prompt: Optional[str] = None,
    ) -> Dict[int, torch.Tensor]:
        """Return hidden state vectors for requested layers."""
        raise NotImplementedError

    @abstractmethod
    def generate_description(
        self,
        frames: np.ndarray,
        prompt: str,
        max_new_tokens: Optional[int] = None,
    ) -> str:
        raise NotImplementedError
