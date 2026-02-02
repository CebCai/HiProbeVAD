from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ModelConfig:
    backend: str = "internvl"
    model_path: str = ""
    device: str = "cuda"
    dtype: str = "bfloat16"
    use_remote_code: bool = True
    image_size: int = 448
    segment_frames: int = 24
    keyframes: int = 8
    prompt: str = "Describe the video and answer: is there any anomaly?"
    explain_prompt: str = "Describe the anomalous event in detail."
    internvl_max_tiles: int = 1
    internvl_use_thumbnail: bool = True
    conv_mode: Optional[str] = None
    target_layer: Optional[int] = None
    max_new_tokens_first: int = 1
    max_new_tokens_explain: int = 256
    temperature: float = 0.0
    top_p: float = 0.1
    num_beams: int = 1


@dataclass
class DataConfig:
    manifest_path: str = ""
    video_root: Optional[str] = None
    label_key: str = "label"
    path_key: str = "video"
    normal_label: str = "N"
    anomaly_label: str = "A"
    subset_percent: float = 1.0
    seed: int = 42


@dataclass
class DLSPConfig:
    num_layers: int = 32
    num_bins: int = 100


@dataclass
class ScorerConfig:
    max_iter: int = 1000
    solver: str = "lbfgs"
    C: float = 1.0
    class_weight: Optional[str] = None


@dataclass
class LocalizationConfig:
    gaussian_kernel_size: int = 9
    gaussian_sigma: float = 0.4
    kappa: float = 0.2
    min_duration_seconds: float = 0.0


@dataclass
class OutputConfig:
    output_dir: str = "./outputs"
    activations_dir: str = "./outputs/activations"
    plots_dir: str = "./outputs/plots"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    dlsp: DLSPConfig = field(default_factory=DLSPConfig)
    scorer: ScorerConfig = field(default_factory=ScorerConfig)
    localization: LocalizationConfig = field(default_factory=LocalizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    extra: Dict[str, Any] = field(default_factory=dict)
