"""
visualization.py
----------------
Plotting utilities for the deepfake detection experiments.

Functions
---------
  plot_roc_curve(...)           -> saved PNG
  plot_det_curve(...)           -> saved PNG
  plot_confusion_matrix(...)    -> saved PNG
  plot_training_curves(...)     -> saved PNG
  plot_comparison_table(...)    -> saved PNG
  plot_per_attack_eer(...)      -> saved PNG
  plot_combined_roc(...)        -> saved PNG
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve

matplotlib.use("Agg")   # non-interactive backend — safe in headless environments

logger = logging.getLogger(__name__)

PALETTE = {
    "MFCC + SVM":           "#E76F51",
    "CNN Mel Spectrogram":  "#2A9D8F",
    "Wav2Vec2 Fine-tune":   "#264653",
    "default":              "#457B9D",
}


def _get_color(model_name: str) -> str:
    return PALETTE.get(model_name, PALETTE["default"])


def _save(fig: plt.Figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Plot saved: %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# ROC Curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a ROC curve with AUC annotation and the EER operating point."""
    from sklearn.metrics import auc

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer_fpr = fpr[eer_idx]
    eer_tpr = tpr[eer_idx]

    color = _get_color(model_name)
    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(fpr, tpr, color=color, lw=2, label=f"{model_name} (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
    ax.scatter(eer_fpr, eer_tpr, color="red", zorder=5,
               label=f"EER = {((1 - eer_tpr + eer_fpr) / 2):.4f}")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curve — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# DET Curve  (standard in speaker verification / anti-spoofing community)
# ─────────────────────────────────────────────────────────────────────────────

def plot_det_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot a DET (Detection Error Tradeoff) curve — FPR vs FNR on a normal
    deviate scale.  Requires scipy.
    """
    try:
        from scipy.stats import norm as sp_norm
    except ImportError:
        logger.warning("scipy not installed — DET curve requires scipy. Skipping.")
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "scipy required", ha="center", va="center")
        if save_path:
            _save(fig, save_path)
        return fig

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr

    fpr_clip = np.clip(fpr, 1e-4, 1 - 1e-4)
    fnr_clip = np.clip(fnr, 1e-4, 1 - 1e-4)

    fpr_norm = sp_norm.ppf(fpr_clip)
    fnr_norm = sp_norm.ppf(fnr_clip)

    color = _get_color(model_name)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_norm, fnr_norm, color=color, lw=2, label=model_name)

    ticks = [0.001, 0.01, 0.05, 0.1, 0.2, 0.4]
    tick_labels = [f"{t * 100:.1f}%" for t in ticks]
    tick_locs = [sp_norm.ppf(t) for t in ticks]
    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels(tick_labels)

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("False Negative Rate", fontsize=12)
    ax.set_title(f"DET Curve — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Confusion Matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    model_name: str = "Model",
    threshold: float = 0.5,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot a normalised confusion matrix (row-normalised percentages)."""
    y_pred = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, normalize="true")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=["Bonafide", "Spoof"],
        yticklabels=["Bonafide", "Spoof"],
        ax=ax,
        cbar_kws={"label": "%"},
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    title_thresh = f" (thr={threshold:.3f})" if threshold != 0.5 else ""
    ax.set_title(
        f"Confusion Matrix — {model_name}{title_thresh}",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Per-attack EER bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_attack_eer(
    per_attack_metrics: Dict[str, Dict],
    model_name: str = "Model",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Bar chart of per-attack EER values."""
    attacks = sorted(per_attack_metrics.keys())
    eers = [per_attack_metrics[a]["eer"] for a in attacks]

    color = _get_color(model_name)
    fig, ax = plt.subplots(figsize=(10, 5))

    bars = ax.bar(attacks, eers, color=color, alpha=0.8, edgecolor="white")
    for bar, eer in zip(bars, eers):
        if not np.isnan(eer):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{eer:.3f}", ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Attack Type", fontsize=12)
    ax.set_ylabel("EER", fontsize=12)
    ax.set_title(f"Per-Attack EER — {model_name}", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Training Curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    model_name: str = "Model",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot training and validation loss curves over epochs."""
    epochs = list(range(1, len(train_losses) + 1))
    color  = _get_color(model_name)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, color=color,  lw=2, label="Train Loss")
    ax.plot(epochs, val_losses,   color=color,  lw=2, label="Val Loss", linestyle="--")

    best_epoch = int(np.argmin(val_losses)) + 1
    ax.axvline(x=best_epoch, color="red", linestyle=":", lw=1.5,
               label=f"Best epoch: {best_epoch}")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("BCE Loss", fontsize=12)
    ax.set_title(f"Training Curves — {model_name}", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Comparison Table
# ─────────────────────────────────────────────────────────────────────────────

def plot_comparison_table(
    results_list: List[Dict],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Render a comparison table of all models as a matplotlib figure."""
    if not results_list:
        logger.warning("No results to plot in comparison table.")
        fig, ax = plt.subplots()
        return fig

    cols = ["model", "accuracy_at_eer", "auc", "eer", "min_dcf",
            "training_time_seconds", "model_size_mb", "n_params"]
    display_cols = ["Model", "Acc@EER", "AUC", "EER", "min-DCF",
                    "Train Time (s)", "Size (MB)", "# Params"]

    rows = []
    for r in results_list:
        rows.append([
            r.get("model", "?"),
            f"{r.get('accuracy_at_eer', r.get('accuracy', 0)):.4f}",
            f"{r.get('auc', 0):.4f}",
            f"{r.get('eer', 0):.4f}",
            f"{r.get('min_dcf', 0):.4f}",
            f"{r.get('training_time_seconds', 0):.1f}",
            f"{r.get('model_size_mb', 0):.2f}",
            f"{r.get('n_params', 0):,}",
        ])

    fig, ax = plt.subplots(figsize=(16, max(3, len(rows) * 1.2 + 1.5)))
    ax.axis("off")

    table = ax.table(
        cellText=rows,
        colLabels=display_cols,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.8)

    for col_idx in range(len(display_cols)):
        table[(0, col_idx)].set_facecolor("#264653")
        table[(0, col_idx)].set_text_props(color="white", fontweight="bold")

    for row_idx in range(1, len(rows) + 1):
        bg = "#f0f4f8" if row_idx % 2 == 0 else "white"
        for col_idx in range(len(display_cols)):
            table[(row_idx, col_idx)].set_facecolor(bg)

    ax.set_title(
        "Model Comparison — ASVspoof 2019 LA",
        fontsize=14, fontweight="bold", pad=20,
    )
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Combined ROC comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_combined_roc(
    roc_data: List[Dict],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plot multiple ROC curves on a single axes."""
    from sklearn.metrics import auc

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")

    for entry in roc_data:
        name     = entry["model_name"]
        y_true   = entry["y_true"]
        y_scores = entry["y_scores"]
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, color=_get_color(name),
                label=f"{name} (AUC={roc_auc:.4f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path:
        _save(fig, save_path)
    return fig
