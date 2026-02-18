"""
training.py
-----------
Shared training loop utilities for PyTorch models (CNN and Wav2Vec2).

Features:
  - Generic epoch train / evaluation step
  - Early stopping
  - Metric collection
  - Hardware info logging
  - Reproducible worker seeding
"""

from __future__ import annotations

import logging
import os
import platform
import random
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    logger.info("Global seed set to %d", seed)


def get_worker_init_fn(seed: int = 42) -> Callable[[int], None]:
    """Return a worker_init_fn that seeds each DataLoader worker."""
    def _worker_init_fn(worker_id: int) -> None:
        worker_seed = seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed % (2**32))
        torch.manual_seed(worker_seed)
    return _worker_init_fn


# ─────────────────────────────────────────────────────────────────────────────
# Hardware
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return CUDA device if available, else CPU."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(
            "Using GPU: %s  (VRAM %.1f GB)",
            torch.cuda.get_device_name(0),
            torch.cuda.get_device_properties(0).total_memory / 1e9,
        )
    else:
        device = torch.device("cpu")
        logger.info("GPU not available — using CPU")
    return device


def log_hardware_info() -> Dict[str, str]:
    """Log and return system hardware + library version information."""
    info: Dict[str, str] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda or "N/A",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }

    for pkg_name in ("torchaudio", "transformers", "sklearn", "librosa"):
        try:
            mod = __import__(pkg_name)
            info[pkg_name] = mod.__version__
        except ImportError:
            info[pkg_name] = "N/A"

    for k, v in info.items():
        logger.info("  %-20s: %s", k, v)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Model size utilities
# ─────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Estimate model size in MB based on actual parameter dtypes."""
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return round(total_bytes / (1024 ** 2), 3)


# ─────────────────────────────────────────────────────────────────────────────
# Early Stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Stop training when a monitored metric has not improved for *patience*
    consecutive epochs.

    Parameters
    ----------
    patience  : number of epochs with no improvement before stopping
    mode      : "min" for loss, "max" for accuracy/AUC
    delta     : minimum change to qualify as an improvement
    """

    def __init__(
        self,
        patience: int = 8,
        mode: str = "min",
        delta: float = 1e-4,
    ) -> None:
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        """
        Call after each epoch with the monitored metric value.

        Returns True if training should stop.
        """
        if self.best_score is None:
            self.best_score = score
            return False

        improved = (
            (score < self.best_score - self.delta)
            if self.mode == "min"
            else (score > self.best_score + self.delta)
        )

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            logger.debug(
                "EarlyStopping: no improvement for %d / %d epochs",
                self.counter,
                self.patience,
            )
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info("Early stopping triggered after %d epochs.", self.counter)

        return self.should_stop


# ─────────────────────────────────────────────────────────────────────────────
# Generic Train / Eval Steps
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    scaler: Optional[object] = None,
    gradient_clip: Optional[float] = None,
) -> float:
    """
    Run one full pass over the training DataLoader.

    Returns
    -------
    mean_loss : float  average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in tqdm(loader, desc="  Training", leave=False, unit="batch"):
        inputs, labels, extra_kwargs = _unpack_batch(batch, device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(inputs, **extra_kwargs)
                loss = _compute_loss(criterion, outputs, labels)
            scaler.scale(loss).backward()
            if gradient_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs, **extra_kwargs)
            loss = _compute_loss(criterion, outputs, labels)
            loss.backward()
            if gradient_clip:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate the model on a DataLoader.

    Returns
    -------
    mean_loss  : float
    all_labels : np.ndarray  int ground-truth labels
    all_scores : np.ndarray  float sigmoid probabilities for class 1
    """
    model.eval()
    total_loss = 0.0
    all_labels: List[int] = []
    all_scores: List[float] = []
    n_batches = 0

    for batch in tqdm(loader, desc="  Evaluating", leave=False, unit="batch"):
        inputs, labels, extra_kwargs = _unpack_batch(batch, device)

        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                outputs = model(inputs, **extra_kwargs)
                loss = _compute_loss(criterion, outputs, labels)
        else:
            outputs = model(inputs, **extra_kwargs)
            loss = _compute_loss(criterion, outputs, labels)

        total_loss += loss.item()
        n_batches += 1

        probs = torch.sigmoid(outputs.squeeze(-1)).cpu().numpy()
        all_scores.extend(probs.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    return (
        total_loss / max(n_batches, 1),
        np.array(all_labels, dtype=int),
        np.array(all_scores, dtype=np.float32),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _unpack_batch(
    batch: Tuple,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Move batch to device. Supports both (inputs, labels) tuples and
    (inputs, labels, attention_mask) triples for Wav2Vec2.
    """
    inputs = batch[0].to(device)
    labels = batch[1].float().to(device)
    extra_kwargs: Dict[str, torch.Tensor] = {}
    if len(batch) > 2:
        extra_kwargs["attention_mask"] = batch[2].to(device)
    return inputs, labels, extra_kwargs


def _compute_loss(
    criterion: nn.Module,
    outputs: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Squeeze output to (B,) before BCE loss."""
    return criterion(outputs.squeeze(-1), labels)
