"""
metrics.py
----------
Evaluation metrics for binary deepfake detection.

Exported functions:
  compute_eer(y_true, y_scores)                        -> (float, float)
  compute_min_dcf(y_true, y_scores, ...)               -> float
  compute_metrics(y_true, y_scores, threshold=0.5)     -> dict
  compute_metrics_per_attack(y_true, y_scores, attacks) -> dict
  print_metrics(metrics_dict)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# EER  (linear-interpolation variant for precision)
# ─────────────────────────────────────────────────────────────────────────────

def compute_eer(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute the Equal Error Rate (EER) via linear interpolation
    of the ROC curve for higher precision than simple argmin.

    Returns
    -------
    eer       : float  EER value in [0, 1]
    threshold : float  Decision threshold at the EER operating point
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    diff = fpr - fnr
    sign_changes = np.where(np.diff(np.sign(diff)))[0]

    if len(sign_changes) > 0:
        idx = sign_changes[0]
        alpha = diff[idx] / (diff[idx] - diff[idx + 1])
        eer = float(fpr[idx] + alpha * (fpr[idx + 1] - fpr[idx]))
        threshold = float(
            thresholds[idx] + alpha * (thresholds[idx + 1] - thresholds[idx])
        )
    else:
        eer_idx = np.nanargmin(np.abs(diff))
        eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
        threshold = float(thresholds[eer_idx])

    return eer, threshold


# ─────────────────────────────────────────────────────────────────────────────
# Minimum Detection Cost Function
# ─────────────────────────────────────────────────────────────────────────────

def compute_min_dcf(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float:
    """
    Compute the normalised minimum Detection Cost Function (min-DCF).

    Parameters
    ----------
    p_target : prior probability of target (spoof)
    c_miss   : cost of a miss
    c_fa     : cost of a false alarm
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    default_dcf = min(c_miss * p_target, c_fa * (1 - p_target))
    return float(np.min(dcf) / default_dcf)


# ─────────────────────────────────────────────────────────────────────────────
# Full metrics bundle
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for a binary detection experiment.

    Returns
    -------
    dict with keys: accuracy, accuracy_at_eer, balanced_accuracy, auc,
                    eer, eer_threshold, min_dcf
    """
    y_pred = (y_scores >= threshold).astype(int)
    accuracy = float(accuracy_score(y_true, y_pred))

    eer, eer_threshold = compute_eer(y_true, y_scores)

    y_pred_eer = (y_scores >= eer_threshold).astype(int)
    accuracy_at_eer = float(accuracy_score(y_true, y_pred_eer))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred_eer))

    auc = float(roc_auc_score(y_true, y_scores))
    min_dcf = compute_min_dcf(y_true, y_scores)

    cm = confusion_matrix(y_true, y_pred_eer)

    metrics: Dict[str, float] = {
        "accuracy": round(accuracy, 6),
        "accuracy_at_eer": round(accuracy_at_eer, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "auc": round(auc, 6),
        "eer": round(eer, 6),
        "eer_threshold": round(eer_threshold, 6),
        "min_dcf": round(min_dcf, 6),
    }

    logger.info(
        "Metrics -> Acc: %.4f | Acc@EER: %.4f | AUC: %.4f | EER: %.4f | min-DCF: %.4f",
        accuracy, accuracy_at_eer, auc, eer, min_dcf,
    )
    logger.debug("Confusion matrix (at EER threshold):\n%s", cm)

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Per-attack-type analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics_per_attack(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    attack_types: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute EER and min-DCF per spoofing attack type.

    For each attack, the subset is composed of ALL bonafide eval samples
    plus the spoof samples of that specific attack type.

    Parameters
    ----------
    y_true       : binary labels (0=bonafide, 1=spoof)
    y_scores     : spoof-class scores
    attack_types : per-sample attack string (e.g. "A07", "-" for bonafide)
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    attack_types = np.asarray(attack_types)

    bonafide_mask = y_true == 0
    spoof_attacks = sorted(set(attack_types[~bonafide_mask]))

    results: Dict[str, Dict[str, float]] = {}

    for attack in spoof_attacks:
        if attack == "-":
            continue
        attack_mask = attack_types == attack
        subset_mask = bonafide_mask | attack_mask
        yt = y_true[subset_mask]
        ys = y_scores[subset_mask]

        if len(np.unique(yt)) < 2:
            results[attack] = {
                "eer": float("nan"),
                "min_dcf": float("nan"),
                "n_spoof": int(attack_mask.sum()),
            }
            continue

        eer, _ = compute_eer(yt, ys)
        min_dcf = compute_min_dcf(yt, ys)

        results[attack] = {
            "eer": round(eer, 6),
            "min_dcf": round(min_dcf, 6),
            "n_spoof": int(attack_mask.sum()),
        }

    logger.info("Per-attack EER computed for %d attack types.", len(results))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printing
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics(metrics: Dict[str, float], model_name: str = "") -> None:
    """Pretty-print a metrics dictionary to stdout."""
    header = f" {model_name} " if model_name else " Results "
    print(f"\n{'─' * 50}")
    print(f"{header:^50}")
    print("─" * 50)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:<25} {value:.6f}")
        else:
            print(f"  {key:<25} {value}")
    print("─" * 50)
