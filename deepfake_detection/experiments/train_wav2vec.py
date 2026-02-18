"""
train_wav2vec.py
----------------
Fine-tune Wav2Vec2 for deepfake speech detection on ASVspoof 2019 LA.

Includes:
  - Length-aware normalisation (avoids padding bias)
  - Attention masks for masked mean pooling
  - Layer-wise learning rate decay (LLRD)
  - Gradient accumulation for larger effective batch size
  - Mixed-precision training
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
from models.wav2vec_model import Wav2Vec2Classifier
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
# Custom collate with length-aware normalisation + attention masks
# ─────────────────────────────────────────────────────────────────────────────

def wav2vec_collate_fn(batch):
    """
    Normalise each waveform using only valid (non-padded) samples, then
    build an attention_mask so Wav2Vec2 ignores the padded region.

    Expects 3-element tuples from the dataset: (waveform, label, length).
    Falls back to basic stacking for 2-element tuples.
    """
    if len(batch[0]) == 3:
        waveforms, labels, lengths = zip(*batch)
        batch_size = len(waveforms)
        max_len = waveforms[0].shape[-1]

        input_values = []
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)

        for i, (wf, length) in enumerate(zip(waveforms, lengths)):
            audio = wf.squeeze()  # (T,)
            if length > 0:
                valid = audio[:length].float()
                mean = valid.mean()
                var = ((valid - mean) ** 2).mean()
                std = torch.sqrt(var + 1e-7)
                normalized = torch.zeros_like(audio)
                normalized[:length] = (valid - mean) / std
                attention_mask[i, :length] = 1
            else:
                normalized = torch.zeros_like(audio)
            input_values.append(normalized)

        inputs = torch.stack(input_values, dim=0)  # (B, T)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return inputs, labels_tensor, attention_mask
    else:
        waveforms, labels = zip(*batch)
        inputs = torch.stack(waveforms, dim=0)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return inputs, labels_tensor


# ─────────────────────────────────────────────────────────────────────────────
# Linear warmup + linear decay scheduler
# ─────────────────────────────────────────────────────────────────────────────

def get_linear_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup then linear decay."""
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)
        return max(
            0.0,
            float(num_training_steps - current_step)
            / max(1, num_training_steps - num_warmup_steps),
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Layer-wise learning rate decay (LLRD)
# ─────────────────────────────────────────────────────────────────────────────

def get_llrd_param_groups(
    model: Wav2Vec2Classifier,
    base_lr: float,
    llrd_decay: float,
    head_lr_multiplier: float = 10.0,
) -> List[Dict]:
    """
    Create parameter groups with layer-wise LR decay for the transformer.
    Deeper (earlier) layers get progressively smaller LR.
    """
    param_groups: List[Dict] = []
    covered_ids: set = set()

    head_params = [
        p for n, p in model.named_parameters()
        if "classifier" in n and p.requires_grad
    ]
    param_groups.append({"params": head_params, "lr": base_lr * head_lr_multiplier})
    for p in head_params:
        covered_ids.add(id(p))

    num_layers = model.wav2vec2.config.num_hidden_layers
    for layer_idx in range(num_layers - 1, -1, -1):
        layer_params = [
            p for n, p in model.named_parameters()
            if f"encoder.layers.{layer_idx}." in n and p.requires_grad
        ]
        if layer_params:
            depth_from_top = num_layers - 1 - layer_idx
            lr = base_lr * (llrd_decay ** depth_from_top)
            param_groups.append({"params": layer_params, "lr": lr})
            for p in layer_params:
                covered_ids.add(id(p))

    remaining = [
        p for p in model.parameters()
        if p.requires_grad and id(p) not in covered_ids
    ]
    if remaining:
        lr = base_lr * (llrd_decay ** num_layers)
        param_groups.append({"params": remaining, "lr": lr})

    return param_groups


# ─────────────────────────────────────────────────────────────────────────────
# Experiment
# ─────────────────────────────────────────────────────────────────────────────

def run_wav2vec_experiment(
    kaggle_path: str | Path,
    config: Dict[str, Any],
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full fine-tuning and evaluation pipeline for Wav2Vec2."""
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

    # ── Config sections ─────────────────────────────────────────────────────
    audio_cfg    = config["audio"]
    backbone_cfg = config["backbone"]
    head_cfg     = config["head"]
    train_cfg    = config["training"]
    dl_cfg       = config["dataloader"]

    # ── Datasets (no transform — normalise in collate with length awareness)
    logger.info("Building datasets ...")
    datasets = get_datasets(
        kaggle_path=kaggle_path,
        sample_rate=audio_cfg["sample_rate"],
        max_duration=audio_cfg["max_duration"],
        transform=None,
        numpy_mode=False,
        return_length=True,
    )

    worker_init = get_worker_init_fn(seed)

    train_loader = DataLoader(
        datasets["train"],
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        collate_fn=wav2vec_collate_fn,
        drop_last=True,
        worker_init_fn=worker_init,
    )
    dev_loader = DataLoader(
        datasets["dev"],
        batch_size=train_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        collate_fn=wav2vec_collate_fn,
        worker_init_fn=worker_init,
    )
    eval_loader = DataLoader(
        datasets["eval"],
        batch_size=train_cfg["batch_size"] * 2,
        shuffle=False,
        num_workers=dl_cfg["num_workers"],
        pin_memory=dl_cfg["pin_memory"],
        collate_fn=wav2vec_collate_fn,
        worker_init_fn=worker_init,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = Wav2Vec2Classifier(
        model_name=backbone_cfg["name"],
        hidden_size=head_cfg["hidden_size"],
        dropout=head_cfg["dropout"],
        freeze_feature_extractor=backbone_cfg["freeze_feature_extractor"],
        freeze_transformer_layers=backbone_cfg["freeze_transformer_layers"],
    ).to(device)

    logger.info(
        "Wav2Vec2 model  |  trainable params: %d  |  total size: %.2f MB",
        count_parameters(model),
        model_size_mb(model),
    )

    # ── Loss ─────────────────────────────────────────────────────────────────
    class_weights = datasets["train"].class_weights().to(device)
    pos_weight = class_weights[1] / class_weights[0]
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # ── Optimiser with LLRD ──────────────────────────────────────────────────
    llrd_decay = train_cfg.get("llrd_decay", 1.0)
    if llrd_decay < 1.0:
        logger.info("Using layer-wise LR decay (factor=%.2f)", llrd_decay)
        param_groups = get_llrd_param_groups(
            model,
            base_lr=train_cfg["learning_rate"],
            llrd_decay=llrd_decay,
            head_lr_multiplier=10.0,
        )
    else:
        backbone_params = [
            p for n, p in model.named_parameters()
            if "classifier" not in n and p.requires_grad
        ]
        head_params = [
            p for n, p in model.named_parameters()
            if "classifier" in n and p.requires_grad
        ]
        param_groups = [
            {"params": backbone_params, "lr": train_cfg["learning_rate"]},
            {"params": head_params,     "lr": train_cfg["learning_rate"] * 10},
        ]

    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=train_cfg["weight_decay"],
    )

    # ── Scheduler ─────────────────────────────────────────────────────────────
    accumulation_steps = train_cfg.get("gradient_accumulation_steps", 1)
    steps_per_epoch = -(-len(train_loader) // accumulation_steps)
    num_training_steps = steps_per_epoch * train_cfg["epochs"]
    num_warmup_steps   = int(num_training_steps * train_cfg["warmup_ratio"])

    scheduler = get_linear_warmup_scheduler(
        optimizer, num_warmup_steps, num_training_steps
    )

    # ── AMP ────────────────────────────────────────────────────────────────────
    use_fp16 = config.get("use_fp16", False) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None
    if use_fp16:
        logger.info("Mixed-precision (FP16) training enabled.")

    early_stopping = EarlyStopping(
        patience=train_cfg["early_stopping_patience"],
        mode="min",
    )

    # ── Training loop ────────────────────────────────────────────────────────
    n_epochs = train_cfg["epochs"]
    train_losses: List[float] = []
    dev_losses: List[float] = []
    best_dev_loss = float("inf")
    gradient_clip = train_cfg.get("gradient_clip", 1.0)

    logger.info(
        "Starting fine-tuning for %d epochs (accum=%d, effective_bs=%d) ...",
        n_epochs, accumulation_steps, train_cfg["batch_size"] * accumulation_steps,
    )
    t0 = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        train_loss = _train_epoch_with_scheduler(
            model, train_loader, criterion, optimizer, scheduler, device,
            scaler=scaler,
            gradient_clip=gradient_clip,
            accumulation_steps=accumulation_steps,
        )
        dev_loss, dev_labels, dev_scores = evaluate(
            model, dev_loader, criterion, device, use_amp=use_fp16,
        )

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
    logger.info("Fine-tuning complete in %.1f seconds", training_time)

    # ── Eval ─────────────────────────────────────────────────────────────────
    model.load_state_dict(
        torch.load(model_save_path, map_location=device, weights_only=True)
    )
    _, y_eval, y_scores = evaluate(
        model, eval_loader, criterion, device, use_amp=use_fp16,
    )
    metrics = compute_metrics(y_eval, y_scores)
    print_metrics(metrics, model_name="Wav2Vec2 Fine-tune")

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
        "backbone": backbone_cfg["name"],
        "per_attack_eer": per_attack,
    }

    with open(results_json_path, "w") as fp:
        json.dump(results, fp, indent=2)
    logger.info("Results saved to %s", results_json_path)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_training_curves(
        train_losses=train_losses, val_losses=dev_losses,
        model_name="Wav2Vec2 Fine-tune",
        save_path=plot_dir / "wav2vec_training_curves.png",
    )
    plot_roc_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="Wav2Vec2 Fine-tune",
        save_path=plot_dir / "wav2vec_roc_curve.png",
    )
    plot_det_curve(
        y_true=y_eval, y_scores=y_scores,
        model_name="Wav2Vec2 Fine-tune",
        save_path=plot_dir / "wav2vec_det_curve.png",
    )
    plot_confusion_matrix(
        y_true=y_eval, y_scores=y_scores,
        model_name="Wav2Vec2 Fine-tune",
        threshold=metrics["eer_threshold"],
        save_path=plot_dir / "wav2vec_confusion_matrix.png",
    )
    plot_per_attack_eer(
        per_attack, model_name="Wav2Vec2 Fine-tune",
        save_path=plot_dir / "wav2vec_per_attack_eer.png",
    )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Training step with per-step scheduler + gradient accumulation
# ─────────────────────────────────────────────────────────────────────────────

def _train_epoch_with_scheduler(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    scaler=None,
    gradient_clip: Optional[float] = None,
    accumulation_steps: int = 1,
) -> float:
    """
    Train one epoch with per-step LR scheduling and gradient accumulation.
    """
    from tqdm import tqdm

    model.train()
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(tqdm(loader, desc="  Fine-tuning", leave=False, unit="batch")):
        inputs = batch[0].to(device)
        labels = batch[1].float().to(device)
        extra_kwargs: Dict[str, torch.Tensor] = {}
        if len(batch) > 2:
            extra_kwargs["attention_mask"] = batch[2].to(device)

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(inputs, **extra_kwargs)
                loss = criterion(outputs.squeeze(-1), labels)
                loss = loss / accumulation_steps
            scaler.scale(loss).backward()
        else:
            outputs = model(inputs, **extra_kwargs)
            loss = criterion(outputs.squeeze(-1), labels)
            loss = loss / accumulation_steps
            loss.backward()

        if (step + 1) % accumulation_steps == 0 or (step + 1) == len(loader):
            if scaler is not None:
                if gradient_clip:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if gradient_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()

            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accumulation_steps
        n_batches += 1

    return total_loss / max(n_batches, 1)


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
        description="Fine-tune Wav2Vec2 for deepfake detection — ASVspoof 2019 LA"
    )
    parser.add_argument("--kaggle_path", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/wav2vec_config.yaml")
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

    results = run_wav2vec_experiment(
        kaggle_path=args.kaggle_path,
        config=config,
        project_root=project_root,
    )
    print(json.dumps(results, indent=2))
