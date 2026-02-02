from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .config.schema import DataConfig, LocalizationConfig, ModelConfig, OutputConfig
from .dlsp import DLSPResult, compute_dlsp
from .io.features import save_feature_record, stack_layer_features
from .io.manifest import load_manifest
from .io.video import read_video_segments
from .localization import adaptive_threshold, localize_segments, smooth_probs
from .plotting import plot_anomaly_curve
from .models.base import BackendBase
from .scorer import ScorerConfig, ScorerStats, score_features, train_logistic_regression
from .utils.seed import set_seed


def _label_to_int(label: str, normal_label: str, anomaly_label: str) -> int:
    if label == anomaly_label:
        return 1
    if label == normal_label:
        return 0
    raise ValueError(f"Unknown label {label}, expected {normal_label} or {anomaly_label}")


def training_manifest(cfg):
    items = load_manifest(cfg.manifest_path)
    seen, train, labels = set(), [], []
    for item in items:
        key = Path(item[cfg.path_key]).stem.casefold()
        if key in seen:
            raise ValueError(f"Duplicate video ID: {key}")
        seen.add(key)
        split = item.get("split", "train")
        if split in {"val", "validation", "test"}:
            continue
        if split != "train":
            raise ValueError(f"Unknown split: {split}")
        label = _label_to_int(item[cfg.label_key], cfg.normal_label, cfg.anomaly_label)
        train.append(item)
        labels.append(label)
    if set(labels) != {0, 1} or not 0 < cfg.subset_percent <= 1:
        raise ValueError("Provide both training classes and a fraction in (0, 1]")
    if cfg.subset_percent == 1:
        return train

    size = max(2, int(len(train) * cfg.subset_percent))
    rng = np.random.default_rng(cfg.seed)
    indices = rng.choice(len(train), size=size, replace=False)
    # Keep the seeded draw unless a class is missing.
    labels = np.asarray(labels)
    if np.unique(labels[indices]).size == 1:
        indices[-1] = rng.choice(np.flatnonzero(labels != labels[indices[0]]))
    return [train[i] for i in indices]


def extract_features_from_manifest(
    backend: BackendBase,
    model_cfg: ModelConfig,
    data_cfg: DataConfig,
    output_cfg: OutputConfig,
    layers: Optional[Iterable[int]] = None,
    save: bool = True,
) -> List[Dict]:
    set_seed(data_cfg.seed)
    records: List[Dict] = []
    manifest = training_manifest(data_cfg)
    count = backend.num_layers()
    layers = list(range(count)) if layers is None else list(layers)
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= count:
        raise ValueError("Invalid layer selection")
    folder = Path(output_cfg.activations_dir)
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.glob("*.pkl")) or (folder / "features.json").exists():
            raise FileExistsError("Use a fresh activation directory for each extraction")

    for item in manifest:
        video_path = item[data_cfg.path_key]
        if data_cfg.video_root:
            video_path = str(Path(data_cfg.video_root) / video_path)
        label = _label_to_int(item[data_cfg.label_key], data_cfg.normal_label, data_cfg.anomaly_label)

        segments, fps = read_video_segments(
            video_path,
            segment_frames=model_cfg.segment_frames,
            keyframes=model_cfg.keyframes,
        )
        for seg_idx, segment in enumerate(segments):
            hidden = backend.extract_hidden_states(
                segment,
                layers=layers,
                max_new_tokens=model_cfg.max_new_tokens_first,
                prompt=model_cfg.prompt,
            )
            if set(hidden) != set(layers):
                raise ValueError(f"Missing hidden state in {video_path} segment {seg_idx}")
            hidden_list = [hidden[i].detach().float().cpu().numpy() for i in layers]
            record = {
                "video": video_path,
                "segment_index": seg_idx,
                "fps": fps,
                "label": label,
                "hidden_state": hidden_list,
                "layer_ids": layers,
            }
            records.append(record)

            if save:
                out_name = f"{Path(video_path).stem}_seg{seg_idx}.pkl"
                save_feature_record(os.path.join(output_cfg.activations_dir, out_name), record)

    if save:
        index = {
            "files": sorted(f"{Path(r['video']).stem}_seg{r['segment_index']}.pkl" for r in records),
            "manifest": manifest, "root": data_cfg.video_root,
            "model": vars(model_cfg), "layers": layers,
            "label_map": [data_cfg.normal_label, data_cfg.anomaly_label],
        }
        (folder / "features.json").write_text(json.dumps(index), encoding="utf-8")
    return records


def run_dlsp_from_records(records: List[Dict], num_bins: int) -> DLSPResult:
    features_by_layer, labels = stack_layer_features(records)
    result = compute_dlsp(features_by_layer, labels, num_bins=num_bins)
    result.layer_ids = sorted(features_by_layer)
    return result


def train_scorer_from_records(
    records: List[Dict],
    layer: int,
    scorer_cfg: ScorerConfig,
) -> Tuple[object, ScorerStats]:
    by_layer, y = stack_layer_features(records)
    if layer not in by_layer:
        raise ValueError(f"Layer {layer} was not extracted")
    X = by_layer[layer]
    return train_logistic_regression(X, y, scorer_cfg)


def infer_video(
    backend: BackendBase,
    model_cfg: ModelConfig,
    loc_cfg: LocalizationConfig,
    output_cfg: OutputConfig,
    model,
    scorer_stats: ScorerStats,
    video_path: str,
    explain: bool = False,
) -> Dict:
    out_path = Path(output_cfg.output_dir) / f"{Path(video_path).stem}_results.json"
    if out_path.exists():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if previous.get("video") != str(video_path):
            raise ValueError(f"Another video already uses {out_path}")
    segments, fps, total_frames = read_video_segments(
        video_path,
        return_total_frames=True,
        segment_frames=model_cfg.segment_frames,
        keyframes=model_cfg.keyframes,
    )
    probs: List[float] = []
    for segment in segments:
        hidden = backend.extract_hidden_states(
            segment,
            layers=[model_cfg.target_layer] if model_cfg.target_layer is not None else None,
            max_new_tokens=model_cfg.max_new_tokens_first,
            prompt=model_cfg.prompt,
        )
        if not hidden:
            raise ValueError(f"Missing features for {video_path} at segment {len(probs)}")
        layer_id = model_cfg.target_layer if model_cfg.target_layer is not None else max(hidden.keys())
        feat = np.array(hidden[layer_id].detach().float().cpu().numpy(), dtype=np.float32).reshape(1, -1)
        prob = score_features(model, feat)[0]
        probs.append(float(prob))

    probs_arr = np.array(probs)
    smooth = smooth_probs(probs_arr, loc_cfg.gaussian_kernel_size, loc_cfg.gaussian_sigma)
    threshold = adaptive_threshold(scorer_stats.mean, scorer_stats.std, loc_cfg.kappa)
    segments_out = localize_segments(
        smooth,
        fps=fps,
        segment_frames=model_cfg.segment_frames,
        threshold=threshold,
        min_duration=loc_cfg.min_duration_seconds,
        total_frames=total_frames,
    )

    results = {
        "video": str(video_path),
        "total_frames": total_frames,
        "fps": fps,
        "segment_frames": model_cfg.segment_frames,
        "probabilities": probs,
        "smoothed_probabilities": smooth.tolist(),
        "threshold": threshold,
        "segments": [seg.__dict__ for seg in segments_out],
        "scorer_stats": {"mean": scorer_stats.mean, "std": scorer_stats.std},
    }

    if probs:
        time_points = [i * model_cfg.segment_frames / fps for i in range(len(probs))]
        plot_path = os.path.join(
            output_cfg.plots_dir,
            f"{Path(video_path).stem}_anomaly_plot.png",
        )
        plot_anomaly_curve(time_points, smooth.tolist(), threshold, plot_path)
        results["plot_path"] = plot_path

    if explain and segments_out:
        descriptions = []
        for seg in segments_out:
            combined = np.concatenate(segments[seg.start_index:seg.end_index], axis=0)
            desc = backend.generate_description(
                combined,
                model_cfg.explain_prompt,
                max_new_tokens=model_cfg.max_new_tokens_explain,
            )
            descriptions.append(
                {
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "description": desc,
                }
            )
        results["descriptions"] = descriptions

    os.makedirs(output_cfg.output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results
