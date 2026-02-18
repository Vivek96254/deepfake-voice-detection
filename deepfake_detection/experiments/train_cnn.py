"""
train_cnn.py
------------
Train and evaluate the CNN on Mel Spectrogram pipeline.

Includes:
  - Per-sample normalised log-Mel spectrograms
  - Optional mixed-precision training
  - Spatial dropout between conv blocks
  - Reproducible DataLoader worker seeding
  - Per-attack-type evaluation
  - DET curve and EER-threshold confusion matrix
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import get_datasets
from models.cnn_model import MelSpectrogramCNN
from utils.feature_extraction import MelSpectrogramExtractor
from utils.metrics import (
    compute_metrics,
    compute_metrics_per_attack,
    print_metrics,
)
from utils.training import (
    EarlyStopping,
    count_parameters,
    evaluate,
    get_device,
    get_worker_init_fn,
    log_hardware_info,
    model_size_mb,
    set_seed,
    train_one_epoch,
)
from utils.visualization import (
    plot_confusion_matrix,
    plot_det_curve,
    plot_per_attack_eer,
    plot_roc_curve,
    plot_training_curves,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Experiment
# ─────────────────────────────────────────────────────────────────────────────

def run_cnn_experiment(
    kaggle_path: str | Path,
    config: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full training and evaluation pipeline for the CNN model."""
    project_root = Path(project_root or Path.cwd())
    seed = config.get("seed", 42)
    set_seed(seed)
    log_hardware_info()
    device = get_device()

    # ── Paths ──────────────────────────────────────────────────────────────
    results_json_path = project_root / config["paths"]["results_json"]
    model_save_path   = project_root / config["paths"]["model_save"]
    plot_dir          = project_root / config["paths"]["plot_dir"]
    plot_dir.mkdir(parents=True, exist_ok=True)
    results_json_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Audio / Mel config ──────────────────────────────────────────────────
    audio_cfg = config["audio"]
    mel_cfg   = config["mel"]
    train_cfg = config["training"]
    dl_cfg    = config["dataloader"]

    mel_extractor = MelSpectrogramExtractor(
        sample_rate=audio_cfg["sample_rate"],
        n_mels=mel_cfg["n_mels"],
        n_fft=mel_cfg["n_fft"],
        hop_length=mel_cfg["hop_length"],
        f_min=mel_cfg["f_min"],
        f_max=mel_cfg.get("f_max"),
        normalize=mel_cfg.get("normalize", True),
    )

    # ── Datasets & DataLoaders ───────────────────────────────────────────────
    logger.info("Building datasets ...")
    datasets = get_datasets(
        kaggle_path=kaggle_path,
        sample_rate=audio_cfg["sample_rate"],
        max_duration=audio_cfg["max_duration"],
        transform=mel_extractor,
        numpy_mode=False,
    )

    worker_init = get_worker_init_fn(seed)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        drop_last=True,
        worker_init_fn=worker_init,
    )
    dev_loader = DataLoader(
        datasets["dev"],
        batch_size=train_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        worker_init_fn=worker_init,
    )
    eval_loader = DataLoader(
        datasets["eval"],
        batch_size=train_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        worker_init_fn=worker_init,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    arch_cfg = config["architecture"]
    model = MelSpectrogramCNN(
        conv_channels=arch_cfg["conv_channels"],
        dropout=arch_cfg["dropout"],
        spatial_dropout=arch_cfg.get("spatial_dropout", 0.1),
    ).to(device)

    logger.info(
        "Model: %s  |  params: %d  |  size: %.2f MB",
        config["model_name"],
        count_parameters(model),
        model_size_mb(model),
    )

    # ── Loss & Optimiser ─────────────────────────────────────────────────────
    class_weights = datasets["train"].class_weights().to(device)
    pos_weight = class_weights[1] / class_weights[0]
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )

    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None
    if train_cfg.get("scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=train_cfg.get("scheduler_t_max", train_cfg["epochs"])
        )

    early_stopping = EarlyStopping(
        patience=train_cfg.get("early_stopping_patience", 8),
        mode="min",
    )

    # ── AMP ────────────────────────────────────────────────────────────────
    use_fp16 = train_cfg.get("use_fp16", False) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    if use_fp16:
        logger.info("Mixed-precision (FP16) training enabled for CNN.")

    # ── Training loop ────────────────────────────────────────────────────────
    n_epochs = train_cfg["epochs"]
    train_losses: List[float] = []
    dev_losses: List[float] = []
    best_dev_loss = float("inf")

    logger.info("Starting training for %d epochs ...", n_epochs)
    t0 = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler,
        )
        dev_loss, dev_labels, dev_scores = evaluate(
            model, dev_loader, criterion, device,
            use_amp=use_fp16,
        )

        if scheduler is not None:
            scheduler.step()

        train_losses.append(train_loss)
        dev_losses.append(dev_loss)

        dev_auc = _quick_auc(dev_labels, dev_scores)
        logger.info(
            "Epoch %3d/%d  |  train_loss: %.4f  dev_loss: %.4f  dev_AUC: %.4f",
            epoch, n_epochs, train_loss, dev_loss, dev_auc,
        )

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            torch.save(model.state_dict(), model_save_path)
            logger.info("  -> Best model saved (dev_loss=%.4f)", best_dev_loss)

        if early_stopping(dev_loss):
            logger.info("Early stopping at epoch %d", epoch)
            break

    training_time = time.perf_counter() - t0
    logger.info("Training complete in %.1f seconds", training_time)

    # ── Load best checkpoint & evaluate on test set ──────────────────────────
    model.load_state_dict(
        torch.load(model_save_path, map_location=device, weights_only=True)
    )
    _, y_eval, y_scores = evaluate(
        model, eval_loader, criterion, device, use_amp=use_fp16
    )
    metrics = compute_metrics(y_eval, y_scores)
    print_metrics(metrics, model_name="CNN Mel Spectrogram")

    # ── Per-attack analysis ─────────────────────────────────────────────────
    attack_types = datasets["eval"].attack_types
    per_attack = compute_metrics_per_attack(y_eval, y_scores, attack_types)
    logger.info("Per-attack EER: %s", json.dumps(per_attack, indent=2))

    # ── Results ──────────────────────────────────────────────────────────────
    results: Dict[str, Any] = {
        "model": config["model_name"],
        **metrics,
        "training_time_seconds": round(training_time, 3),
        "model_size_mb": round(model_size_mb(model), 3),
        "n_params": count_parameters(model),
        "epochs_trained": len(train_losses),
        "best_dev_loss": round(best_dev_loss, 6),
        "per_attack_eer": per_attack,
    }

    with open(results_json_path, "w") as fp:
        json.dump(results, fp, indent=2)
    logger.info("Results saved to %s", results_json_path)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses=train_losses, val_losses=dev_losses,
        model_name="CNN Mel Spectrogram",
        save_path=plot_dir / "cnn_training_curves.png",
    )
    plot_roc_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="CNN Mel Spectrogram",
        save_path=plot_dir / "cnn_roc_curve.png",
    )
    plot_det_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="CNN Mel Spectrogram",
        save_path=plot_dir / "cnn_det_curve.png",
    )
    plot_confusion_matrix(
        y_true=y_eval, y_scores=y_scores,
        model_name="CNN Mel Spectrogram",
        threshold=metrics["eer_threshold"],
        save_path=plot_dir / "cnn_confusion_matrix.png",
    )
    plot_per_attack_eer(
        per_attack, model_name="CNN Mel Spectrogram",
        save_path=plot_dir / "cnn_per_attack_eer.png",
    )

    return results


# ─────────────────────────────────────────────────────────────────────────────
def _quick_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_scores))
    except Exception:
        return float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CNN on Mel Spectrogram — ASVspoof 2019 LA"
    )
    parser.add_argument("--kaggle_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/cnn_config.yaml")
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

    results = run_cnn_experiment(
        kaggle_path=args.kaggle_path,
        config=config,
        project_root=project_root,
    )
    print(json.dumps(results, indent=2))
