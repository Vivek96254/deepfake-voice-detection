"""
mfcc_svm.py
-----------
MFCC + RBF SVM baseline for deepfake speech detection.

Pipeline:
  1. Extract MFCC (+ delta) coefficients with librosa
  2. Pool across time (mean + variance)
  3. Train a sklearn SVC with RBF kernel (balanced class weighting)
  4. Persist with joblib
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


class MFCCSVMModel:
    """
    MFCC feature extraction + RBF SVM classifier.

    Parameters
    ----------
    n_mfcc       : number of MFCC coefficients
    kernel       : SVM kernel ('rbf', 'linear', ...)
    C            : SVM regularisation parameter
    gamma        : RBF kernel bandwidth ('scale', 'auto', or float)
    probability  : enable probability estimates (required for AUC / EER)
    class_weight : 'balanced' to auto-weight for class imbalance, or None
    random_state : random seed for reproducibility
    """

    def __init__(
        self,
        n_mfcc: int = 40,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str | float = "scale",
        probability: bool = True,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42,
    ) -> None:
        self.n_mfcc = n_mfcc
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.probability = probability
        self.class_weight = class_weight
        self.random_state = random_state

        self.pipeline: Pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel=kernel,
                        C=C,
                        gamma=gamma,
                        probability=probability,
                        class_weight=class_weight,
                        random_state=random_state,
                        cache_size=2000,
                    ),
                ),
            ]
        )
        self._is_fitted = False

    # ──────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MFCCSVMModel":
        """
        Fit the scaler + SVM on the feature matrix.

        Parameters
        ----------
        X : np.ndarray  shape (N, feature_dim)
        y : np.ndarray  shape (N,)  int labels (0=bonafide, 1=spoof)
        """
        logger.info(
            "Fitting SVM on %d samples  (features=%d, bonafide=%d, spoof=%d)",
            len(X),
            X.shape[1],
            (y == 0).sum(),
            (y == 1).sum(),
        )
        self.pipeline.fit(X, y)
        self._is_fitted = True
        logger.info("SVM training complete.")
        return self

    # ──────────────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return hard class predictions (0 or 1)."""
        self._check_fitted()
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates  shape (N, 2)."""
        self._check_fitted()
        if not self.probability:
            raise RuntimeError(
                "probability=False. Re-initialise with probability=True to get scores."
            )
        return self.pipeline.predict_proba(X)

    def spoof_scores(self, X: np.ndarray) -> np.ndarray:
        """Return the spoof-class probability (column 1) as a 1-D array."""
        return self.predict_proba(X)[:, 1]

    # ──────────────────────────────────────────────────────────
    def save(self, path: str | Path) -> None:
        """Persist the fitted pipeline with joblib."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)
        size_mb = os.path.getsize(path) / (1024 ** 2)
        logger.info("Model saved to %s  (%.2f MB)", path, size_mb)

    @classmethod
    def load(cls, path: str | Path) -> "MFCCSVMModel":
        """Load a previously saved MFCCSVMModel from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        instance = cls.__new__(cls)
        instance.pipeline = joblib.load(path)
        instance._is_fitted = True
        svm = instance.pipeline.named_steps["svm"]
        instance.kernel = svm.kernel
        instance.C = svm.C
        instance.gamma = svm.gamma
        instance.probability = hasattr(svm, "predict_proba")
        instance.class_weight = svm.class_weight
        instance.random_state = svm.random_state
        instance.n_mfcc = 0  # cannot infer from saved pipeline
        logger.info("Model loaded from %s", path)
        return instance

    # ──────────────────────────────────────────────────────────
    def n_support_vectors(self) -> int:
        """Return total number of support vectors."""
        self._check_fitted()
        return int(self.pipeline.named_steps["svm"].support_vectors_.shape[0])

    def n_parameters(self) -> int:
        """
        Estimate total SVM model parameters:
        support_vectors (n_sv * dim) + dual_coefs (n_sv) + intercept (1).
        """
        self._check_fitted()
        svm = self.pipeline.named_steps["svm"]
        n_sv = svm.support_vectors_.shape[0]
        dim = svm.support_vectors_.shape[1]
        return n_sv * (dim + 1) + 1

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call .fit() first.")

    def __repr__(self) -> str:
        return (
            f"MFCCSVMModel(n_mfcc={self.n_mfcc}, kernel='{self.kernel}', "
            f"C={self.C}, gamma='{self.gamma}', class_weight='{self.class_weight}', "
            f"fitted={self._is_fitted})"
        )
