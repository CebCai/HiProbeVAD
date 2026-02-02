from __future__ import annotations

import os
from typing import List

import matplotlib.pyplot as plt
import numpy as np


def plot_anomaly_curve(
    time_points: List[float],
    probs: List[float],
    threshold: float,
    output_path: str,
) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(time_points, probs, label="Anomaly Probability")
    plt.axhline(y=threshold, color="r", linestyle="--", label=f"Threshold ({threshold:.2f})")
    plt.fill_between(time_points, probs, threshold, where=np.array(probs) > threshold, color="red", alpha=0.3)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    return output_path
