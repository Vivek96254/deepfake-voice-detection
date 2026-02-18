"""
train_svm.py
------------
End-to-end training and evaluation of the MFCC + SVM baseline.

Includes:
  - Delta / delta-delta MFCC features
  - Feature caching to disk
  - Grid search over C and gamma using the dev set
  - Per-attack-type evaluation
  - class_weight='balanced' for imbalance handling
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import ASVspoofNumpyDataset, get_datasets
from models.mfcc_svm import MFCCSVMModel
from utils.feature_extraction import MFCCExtractor
from utils.metrics import (
    compute_eer,
    compute_metrics,
    compute_metrics_per_attack,
    print_metrics,
)
from utils.training import log_hardware_info, set_seed
from utils.visualization import (
    plot_confusion_matrix,
    plot_det_curve,
    plot_per_attack_eer,
    plot_roc_curve,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cache_key(config: Dict, split: str) -> str:
    """Stable hash of feature-relevant config fields."""
    sig = f"{config['audio']}_{config.get('mfcc', {})}_{config['feature_pooling']}_{split}"
    return hashlib.md5(sig.encode()).hexdigest()[:12]


def extract_features(
    dataset: ASVspoofNumpyDataset,
    extractor: MFCCExtractor,
    desc: str = "Extracting features",
) -> Tuple[np.ndarray, np.ndarray]:
    """Iterate over a dataset and extract MFCC feature vectors."""
    X_list = []
    y_list = []
    for waveform, label in tqdm(dataset, desc=desc, unit="file"):
        feat = extractor(waveform)
        X_list.append(feat)
        y_list.append(label)
    return np.stack(X_list, axis=0), np.array(y_list, dtype=int)


def extract_features_cached(
    dataset: ASVspoofNumpyDataset,
    extractor: MFCCExtractor,
    split: str,
    config: Dict,
    project_root: Path,
    desc: str = "Features",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract features with on-disk caching."""
    cache_dir = project_root / "results" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"mfcc_{split}_{_cache_key(config, split)}.npz"

    if cache_path.exists():
        logger.info("Loading cached %s features from %s", split, cache_path)
        data = np.load(cache_path)
        return data["X"], data["y"]

    X, y = extract_features(dataset, extractor, f"{desc} ({split})")
    np.savez(cache_path, X=X, y=y)
    logger.info("Cached %s features -> %s", split, cache_path)
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# Grid search
# ─────────────────────────────────────────────────────────────────────────────

def _grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    config: Dict,
) -> Dict[str, Any]:
    """Tune C and gamma on the dev set; return best params."""
    svm_cfg = config["svm"]
    C_values = svm_cfg.get("grid_search_C", [svm_cfg["C"]])
    gamma_values = svm_cfg.get("grid_search_gamma", [svm_cfg["gamma"]])

    logger.info(
        "Grid search: %d C x %d gamma = %d combinations",
        len(C_values), len(gamma_values), len(C_values) * len(gamma_values),
    )

    best_eer = float("inf")
    best_params: Dict[str, Any] = {"C": svm_cfg["C"], "gamma": svm_cfg["gamma"]}

    for C in C_values:
        for gamma in gamma_values:
            model = MFCCSVMModel(
                n_mfcc=config["audio"]["n_mfcc"],
                kernel=svm_cfg["kernel"],
                C=C,
                gamma=gamma,
                probability=True,
                class_weight=svm_cfg.get("class_weight", "balanced"),
                random_state=config.get("seed", 42),
            )
            model.fit(X_train, y_train)
            scores = model.spoof_scores(X_dev)
            eer, _ = compute_eer(y_dev, scores)
            logger.info("  C=%-8s gamma=%-8s -> dev EER: %.4f", C, gamma, eer)

            if eer < best_eer:
                best_eer = eer
                best_params = {"C": C, "gamma": gamma}

    logger.info(
        "Best params: C=%s, gamma=%s (dev EER=%.4f)",
        best_params["C"], best_params["gamma"], best_eer,
    )
    return best_params


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment
# ─────────────────────────────────────────────────────────────────────────────

def run_svm_experiment(
    kaggle_path: str | Path,
    config: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run the full MFCC + SVM experiment."""
    project_root = Path(project_root or Path.cwd())
    set_seed(config.get("seed", 42))
    log_hardware_info()

    # ── Paths ──────────────────────────────────────────────────────────────
    results_json_path = project_root / config["paths"]["results_json"]
    model_save_path   = project_root / config["paths"]["model_save"]
    plot_dir          = project_root / config["paths"]["plot_dir"]
    plot_dir.mkdir(parents=True, exist_ok=True)
    results_json_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Audio config ────────────────────────────────────────────────────────
    audio_cfg = config["audio"]
    mfcc_cfg  = config.get("mfcc", {})
    sample_rate  = audio_cfg["sample_rate"]
    max_duration = audio_cfg["max_duration"]
    n_mfcc       = audio_cfg["n_mfcc"]
    pooling      = config["feature_pooling"]

    # ── Datasets ────────────────────────────────────────────────────────────
    logger.info("Loading datasets ...")
    datasets = get_datasets(
        kaggle_path=kaggle_path,
        sample_rate=sample_rate,
        max_duration=max_duration,
        numpy_mode=True,
    )

    # ── Feature extractor ───────────────────────────────────────────────────
    extractor = MFCCExtractor(
        sample_rate=sample_rate,
        n_mfcc=n_mfcc,
        pooling=pooling,
        use_delta=mfcc_cfg.get("use_delta", True),
        use_delta_delta=mfcc_cfg.get("use_delta_delta", True),
        n_fft=mfcc_cfg.get("n_fft", 2048),
        hop_length=mfcc_cfg.get("hop_length", 512),
        n_mels=mfcc_cfg.get("n_mels", 128),
    )

    # ── Feature extraction (with caching) ──────────────────────────────────
    logger.info("Extracting MFCC features ...")
    X_train, y_train = extract_features_cached(
        datasets["train"], extractor, "train", config, project_root
    )
    X_dev, y_dev = extract_features_cached(
        datasets["dev"], extractor, "dev", config, project_root
    )
    X_eval, y_eval = extract_features_cached(
        datasets["eval"], extractor, "eval", config, project_root
    )

    logger.info(
        "Feature shapes — train: %s  dev: %s  eval: %s",
        X_train.shape, X_dev.shape, X_eval.shape,
    )

    # ── Grid search on dev set ─────────────────────────────────────────────
    svm_cfg = config["svm"]
    if svm_cfg.get("grid_search", False):
        best_params = _grid_search(X_train, y_train, X_dev, y_dev, config)
    else:
        best_params = {"C": svm_cfg["C"], "gamma": svm_cfg["gamma"]}

    # ── Model ───────────────────────────────────────────────────────────────
    model = MFCCSVMModel(
        n_mfcc=n_mfcc,
        kernel=svm_cfg["kernel"],
        C=best_params["C"],
        gamma=best_params["gamma"],
        probability=svm_cfg["probability"],
        class_weight=svm_cfg.get("class_weight", "balanced"),
        random_state=config.get("seed", 42),
    )

    # ── Training ─────────────────────────────────────────────────────────────
    logger.info("Training SVM ...")
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - t0
    logger.info("Training time: %.2f seconds", training_time)

    # ── Evaluation on test (eval) set ────────────────────────────────────────
    logger.info("Evaluating on eval set ...")
    y_scores = model.spoof_scores(X_eval)
    metrics  = compute_metrics(y_eval, y_scores)
    print_metrics(metrics, model_name="MFCC + SVM")

    # ── Per-attack analysis ─────────────────────────────────────────────────
    attack_types = datasets["eval"].attack_types
    per_attack = compute_metrics_per_attack(y_eval, y_scores, attack_types)
    logger.info("Per-attack EER: %s", json.dumps(per_attack, indent=2))

    # ── Save model ───────────────────────────────────────────────────────────
    model.save(model_save_path)

    # ── Model size ───────────────────────────────────────────────────────────
    model_size = os.path.getsize(model_save_path) / (1024 ** 2)

    # ── Build results dict ───────────────────────────────────────────────────
    results: Dict[str, Any] = {
        "model": config["model_name"],
        **metrics,
        "training_time_seconds": round(training_time, 3),
        "model_size_mb": round(model_size, 3),
        "n_params": model.n_parameters(),
        "n_support_vectors": model.n_support_vectors(),
        "feature_dim": extractor.feature_dim,
        "n_mfcc": n_mfcc,
        "pooling": pooling,
        "svm_kernel": svm_cfg["kernel"],
        "C": best_params["C"],
        "gamma": best_params["gamma"],
        "per_attack_eer": per_attack,
    }

    # ── Persist results ──────────────────────────────────────────────────────
    with open(results_json_path, "w") as fp:
        json.dump(results, fp, indent=2)
    logger.info("Results saved to %s", results_json_path)

    # ── Visualisations ────────────────────────────────────────────────────────
    plot_roc_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="MFCC + SVM",
        save_path=plot_dir / "svm_roc_curve.png",
    )
    plot_det_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="MFCC + SVM",
        save_path=plot_dir / "svm_det_curve.png",
    )
    plot_confusion_matrix(
        y_true=y_eval, y_scores=y_scores,
        model_name="MFCC + SVM",
        threshold=metrics["eer_threshold"],
        save_path=plot_dir / "svm_confusion_matrix.png",
    )
    plot_per_attack_eer(
        per_attack, model_name="MFCC + SVM",
        save_path=plot_dir / "svm_per_attack_eer.png",
    )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MFCC + SVM model on ASVspoof 2019 LA"
    )
    parser.add_argument("--kaggle_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/svm_config.yaml")
    parser.add_argument(
        "--log_level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    project_root = Path(__file__).resolve().parent.parent
    with open(args.config) as fp:
        config = yaml.safe_load(fp)

    results = run_svm_experiment(
        kaggle_path=args.kaggle_path,
        config=config,
        project_root=project_root,
    )
    print(json.dumps(results, indent=2))
