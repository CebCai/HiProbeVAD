from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config.loader import load_config
from .config.schema import ExperimentConfig
from .io.features import load_feature_records
from .pipeline import (
    extract_features_from_manifest,
    infer_video as pipeline_infer_video,
    run_dlsp_from_records,
    training_manifest,
    train_scorer_from_records,
)
from .models.factory import create_backend
from .scorer import ScorerStats, load_model, save_model


def _load_experiment_config(path: str) -> ExperimentConfig:
    if not path:
        raise ValueError("Config path is required")
    return load_config(path)


def extract_features() -> None:
    parser = argparse.ArgumentParser(description="Extract hidden states for HiProbe-VAD.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--layers", type=str, default=None, help="Comma-separated layer ids to extract")
    args = parser.parse_args()

    cfg = _load_experiment_config(args.config)
    backend = create_backend(
        backend=cfg.model.backend,
        model_path=cfg.model.model_path,
        device=cfg.model.device,
        dtype=cfg.model.dtype,
        use_remote_code=cfg.model.use_remote_code,
        image_size=cfg.model.image_size,
        conv_mode=cfg.model.conv_mode,
        internvl_max_tiles=cfg.model.internvl_max_tiles,
        internvl_use_thumbnail=cfg.model.internvl_use_thumbnail,
    )

    layers = None
    if args.layers:
        layers = [int(x) for x in args.layers.split(",")]

    extract_features_from_manifest(backend, cfg.model, cfg.data, cfg.output, layers=layers, save=True)


def _training_records(folder, cfg):
    records = load_feature_records(folder)
    index = json.loads((Path(folder) / "features.json").read_text(encoding="utf-8"))
    if (index["manifest"] != training_manifest(cfg.data) or index["root"] != cfg.data.video_root
            or index["label_map"] != [cfg.data.normal_label, cfg.data.anomaly_label]
            or index["model"] != vars(cfg.model)):
        raise ValueError("Features do not match the training manifest or model configuration")
    return records


def run_dlsp() -> None:
    parser = argparse.ArgumentParser(description="Run DLSP to select optimal layer.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--activations-dir", required=True, help="Directory with extracted features (.pkl)")
    parser.add_argument("--output", required=True, help="Output JSON path for DLSP metrics")
    args = parser.parse_args()

    cfg = _load_experiment_config(args.config)
    records = _training_records(args.activations_dir, cfg)
    result = run_dlsp_from_records(records, num_bins=cfg.dlsp.num_bins)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result.__dict__, f, indent=2)


def train_scorer() -> None:
    parser = argparse.ArgumentParser(description="Train logistic regression scorer.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--activations-dir", required=True, help="Directory with extracted features (.pkl)")
    parser.add_argument("--layer", type=int, required=True, help="Layer id selected by DLSP")
    parser.add_argument("--output-model", required=True, help="Path to save model (.joblib)")
    parser.add_argument("--output-stats", required=True, help="Path to save scorer stats (json)")
    args = parser.parse_args()

    cfg = _load_experiment_config(args.config)
    records = _training_records(args.activations_dir, cfg)
    model, stats = train_scorer_from_records(records, args.layer, cfg.scorer)
    model.hiprobe_layer_ = args.layer
    model.hiprobe_config_ = vars(cfg.model).copy()
    model.hiprobe_stats_ = (stats.mean, stats.std)
    model.training_videos_ = sorted({Path(r["video"]).stem.casefold() for r in records})
    Path(args.output_model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_stats).parent.mkdir(parents=True, exist_ok=True)
    save_model(model, args.output_model)
    with open(args.output_stats, "w", encoding="utf-8") as f:
        json.dump({"mean": stats.mean, "std": stats.std, "layer": args.layer}, f, indent=2)


def infer_video() -> None:
    parser = argparse.ArgumentParser(description="Run HiProbe-VAD inference on a video.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--model", required=True, help="Path to trained scorer model (.joblib)")
    parser.add_argument("--stats", required=True, help="Path to scorer stats JSON")
    parser.add_argument("--layer", type=int, required=True, help="Layer id for scorer")
    parser.add_argument("--explain", action="store_true", help="Generate text descriptions for anomalies")
    args = parser.parse_args()

    cfg = _load_experiment_config(args.config)
    model = load_model(args.model)
    stats_data = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    scorer_stats = ScorerStats(mean=stats_data["mean"], std=stats_data["std"])
    if (stats_data["layer"] != args.layer or getattr(model, "hiprobe_layer_", args.layer) != args.layer
            or cfg.model.target_layer not in (None, args.layer)):
        raise ValueError("Use the same layer for training and inference")
    if hasattr(model, "hiprobe_config_"):
        keys = ("backend", "model_path", "prompt", "keyframes", "segment_frames", "image_size")
        if any(model.hiprobe_config_[k] != getattr(cfg.model, k) for k in keys):
            raise ValueError("Model settings differ from scorer training")
        if model.hiprobe_stats_ != (scorer_stats.mean, scorer_stats.std):
            raise ValueError("Statistics do not match the scorer")
        if Path(args.video).stem.casefold() in model.training_videos_:
            raise ValueError("Input video already used for training")
    cfg.model.target_layer = args.layer

    backend = create_backend(
        backend=cfg.model.backend,
        model_path=cfg.model.model_path,
        device=cfg.model.device,
        dtype=cfg.model.dtype,
        use_remote_code=cfg.model.use_remote_code,
        image_size=cfg.model.image_size,
        conv_mode=cfg.model.conv_mode,
        internvl_max_tiles=cfg.model.internvl_max_tiles,
        internvl_use_thumbnail=cfg.model.internvl_use_thumbnail,
    )

    pipeline_infer_video(
        backend,
        cfg.model,
        cfg.localization,
        cfg.output,
        model,
        scorer_stats,
        args.video,
        explain=args.explain,
    )


def _aligned_scores(pred, gt, level):
    labels = np.asarray(gt["labels"])
    raw = np.asarray(pred["probabilities"])
    if labels.ndim != 1 or raw.ndim != 1 or not len(raw) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected binary labels and segment probabilities")
    if gt.get("video") and Path(gt["video"]).stem != Path(pred["video"]).stem:
        raise ValueError("Prediction and annotation refer to different videos")
    if level == "segment" or (level == "auto" and len(labels) == len(raw)):
        scores = raw
    else:
        n = pred["total_frames"]
        step = pred["segment_frames"]
        if n <= 0 or step <= 0 or (n + step - 1) // step != len(raw):
            raise ValueError("Incomplete segment predictions")
        values = np.asarray(pred.get("smoothed_probabilities", raw))
        if values.shape != raw.shape:
            raise ValueError("Inconsistent smoothed scores")
        scores = np.repeat(values, step)[:n]
    if len(scores) != len(labels) or not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid scores or label count")
    return labels, scores


def evaluate_results() -> None:
    parser = argparse.ArgumentParser(description="Evaluate prediction scores with ground truth labels.")
    parser.add_argument("--pred-json", required=True, help="Prediction JSON with probabilities")
    parser.add_argument("--gt-json", required=True, help="Ground truth JSON with labels")
    parser.add_argument("--level", choices=["auto", "frame", "segment"], default="auto")
    args = parser.parse_args()

    pred = json.loads(Path(args.pred_json).read_text(encoding="utf-8"))
    gt = json.loads(Path(args.gt_json).read_text(encoding="utf-8"))

    if isinstance(pred, list) or isinstance(gt, list):
        if not isinstance(pred, list) or not isinstance(gt, list):
            raise ValueError("Supply two lists of video records")
        predictions = {Path(x["video"]).stem: x for x in pred}
        annotations = {Path(x["video"]).stem: x for x in gt}
        if (not predictions or predictions.keys() != annotations.keys()
                or len(predictions) != len(pred) or len(annotations) != len(gt)):
            raise ValueError("Missing or duplicate video records")
        # Use the same scoring unit for the whole dataset.
        level = args.level
        if level == "auto":
            frame = any(len(p["probabilities"]) != len(annotations[k]["labels"])
                        for k, p in predictions.items())
            level = "frame" if frame else "segment"
        pairs = [_aligned_scores(p, annotations[k], level) for k, p in predictions.items()]
        y_true, y_scores = (np.concatenate(values) for values in zip(*pairs))
    else:
        y_true, y_scores = _aligned_scores(pred, gt, args.level)
    if len(np.unique(y_true)) < 2:
        raise ValueError("AUC requires both normal and anomalous labels")
    auc = roc_auc_score(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    print(json.dumps({"auc": float(auc), "ap": float(ap)}, indent=2))
