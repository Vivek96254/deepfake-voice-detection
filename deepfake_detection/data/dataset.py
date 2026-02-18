"""
dataset.py
----------
ASVspoof 2019 Logical Access dataset parser and PyTorch Dataset classes.

Protocol file format (space-separated):
    SPEAKER_ID  FILE_NAME  ENV  ATTACK_TYPE  KEY
where KEY is "bonafide" or "spoof".

Supported splits: train | dev | eval
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.audio_processing import (
    load_and_preprocess,
    load_and_preprocess_with_length,
    waveform_to_numpy,
)

logger = logging.getLogger(__name__)

LABEL_MAP: Dict[str, int] = {
    "bonafide": 0,
    "spoof": 1,
}

PROTOCOL_COLS = ["speaker_id", "file_name", "env", "attack_type", "key"]


# ─────────────────────────────────────────────────────────────────────────────
# Protocol parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_protocol(protocol_path: str | Path) -> pd.DataFrame:
    """
    Parse an ASVspoof 2019 LA protocol file into a DataFrame.

    Returns
    -------
    pd.DataFrame with columns: speaker_id, file_name, env, attack_type, key, label
    """
    protocol_path = Path(protocol_path)
    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol file not found: {protocol_path}")

    df = pd.read_csv(
        protocol_path,
        sep=" ",
        header=None,
        names=PROTOCOL_COLS,
    )

    df["label"] = df["key"].map(LABEL_MAP)

    if df["label"].isna().any():
        unknown = df.loc[df["label"].isna(), "key"].unique().tolist()
        raise ValueError(f"Unknown label values in protocol file: {unknown}")

    logger.info(
        "Parsed %s -> %d samples  (bonafide=%d, spoof=%d)",
        protocol_path.name,
        len(df),
        (df["label"] == 0).sum(),
        (df["label"] == 1).sum(),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Dataset discovery helper
# ─────────────────────────────────────────────────────────────────────────────

def find_dataset_root(kaggle_path: str | Path) -> Path:
    """
    Given the raw kagglehub download root, locate the ASVspoof2019 LA
    directory that contains the 'flac' sub-folders and protocol files.
    """
    kaggle_path = Path(kaggle_path)
    for candidate in [kaggle_path / "LA", kaggle_path / "ASVspoof2019" / "LA"]:
        if candidate.is_dir():
            return candidate

    hits = list(kaggle_path.rglob("ASVspoof2019_LA_cm_protocols"))
    if hits:
        return hits[0].parent

    raise RuntimeError(
        f"Cannot locate ASVspoof2019 LA directory under {kaggle_path}. "
        "Please verify the dataset download path."
    )


def build_split_paths(la_root: Path) -> Dict[str, Dict[str, Path]]:
    """
    Build a mapping of split -> {audio_dir, protocol_file}.
    """
    proto_dir = la_root / "ASVspoof2019_LA_cm_protocols"

    splits = {
        "train": {
            "audio_dir": la_root / "ASVspoof2019_LA_train" / "flac",
            "protocol": proto_dir / "ASVspoof2019.LA.cm.train.trn.txt",
        },
        "dev": {
            "audio_dir": la_root / "ASVspoof2019_LA_dev" / "flac",
            "protocol": proto_dir / "ASVspoof2019.LA.cm.dev.trl.txt",
        },
        "eval": {
            "audio_dir": la_root / "ASVspoof2019_LA_eval" / "flac",
            "protocol": proto_dir / "ASVspoof2019.LA.cm.eval.trl.txt",
        },
    }

    for split, paths in splits.items():
        if not paths["audio_dir"].exists():
            logger.warning("Audio directory missing for split '%s': %s", split, paths["audio_dir"])
        if not paths["protocol"].exists():
            logger.warning("Protocol file missing for split '%s': %s", split, paths["protocol"])

    return splits


# ─────────────────────────────────────────────────────────────────────────────
# Base Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ASVspoofDataset(Dataset):
    """
    Minimal ASVspoof 2019 LA Dataset.

    Returns raw waveform tensors of shape (1, T).  Downstream transforms
    (e.g. Mel spectrogram, feature extraction) should be applied via the
    *transform* argument or in the model collate step.

    Parameters
    ----------
    audio_dir      : directory containing .flac files
    protocol_path  : path to the protocol .txt file
    sample_rate    : target sample rate (default 16 kHz)
    max_duration   : max clip length in seconds (pad/truncate)
    transform      : optional callable applied to the waveform tensor
    max_samples    : cap the dataset size (for fast debugging)
    return_length  : also return original audio length (for attention masks)
    """

    def __init__(
        self,
        audio_dir: str | Path,
        protocol_path: str | Path,
        sample_rate: int = 16_000,
        max_duration: float = 4.0,
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None,
        return_length: bool = False,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        self.sample_rate = sample_rate
        self.max_duration = max_duration
        self.transform = transform
        self.return_length = return_length

        self.metadata = parse_protocol(protocol_path)
        if max_samples is not None:
            self.metadata = self.metadata.sample(
                n=min(max_samples, len(self.metadata)), random_state=42
            ).reset_index(drop=True)

        logger.info(
            "ASVspoofDataset ready: %d samples from %s",
            len(self.metadata),
            self.audio_dir,
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, idx: int):
        row = self.metadata.iloc[idx]
        file_path = self.audio_dir / f"{row['file_name']}.flac"

        try:
            if self.return_length:
                waveform, original_length = load_and_preprocess_with_length(
                    file_path,
                    target_sr=self.sample_rate,
                    max_duration=self.max_duration,
                )
            else:
                waveform = load_and_preprocess(
                    file_path,
                    target_sr=self.sample_rate,
                    max_duration=self.max_duration,
                )
                original_length = None
        except Exception as exc:
            logger.warning("Failed to load %s: %s. Returning zeros.", file_path, exc)
            target_length = int(self.sample_rate * self.max_duration)
            waveform = torch.zeros(1, target_length)
            original_length = 0

        if self.transform is not None:
            waveform = self.transform(waveform)

        label = int(row["label"])

        if self.return_length:
            return waveform, label, original_length
        return waveform, label

    # ------------------------------------------------------------------
    @property
    def labels(self) -> List[int]:
        """Return all labels as a Python list."""
        return self.metadata["label"].tolist()

    @property
    def attack_types(self) -> List[str]:
        """Return all attack type strings (e.g. 'A07', '-' for bonafide)."""
        return self.metadata["attack_type"].tolist()

    def class_weights(self) -> torch.Tensor:
        """
        Compute inverse-frequency class weights for imbalanced training.

        Returns
        -------
        torch.Tensor  shape (2,) — weights[0] for bonafide, weights[1] for spoof
        """
        counts = self.metadata["label"].value_counts().sort_index()
        total = len(self.metadata)
        weights = total / (len(counts) * counts.values)
        return torch.tensor(weights, dtype=torch.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Numpy Dataset (used by SVM pipeline — returns numpy arrays)
# ─────────────────────────────────────────────────────────────────────────────

class ASVspoofNumpyDataset(ASVspoofDataset):
    """
    Same as ASVspoofDataset but __getitem__ returns (np.ndarray, int).
    Convenient for librosa-based feature extraction in SVM pipeline.
    """

    def __getitem__(self, idx: int):  # type: ignore[override]
        result = super().__getitem__(idx)
        if self.return_length:
            waveform, label, length = result
            return waveform_to_numpy(waveform), label, length
        waveform, label = result
        return waveform_to_numpy(waveform), label


# ─────────────────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────────────────

def get_datasets(
    kaggle_path: str | Path,
    sample_rate: int = 16_000,
    max_duration: float = 4.0,
    transform: Optional[Callable] = None,
    numpy_mode: bool = False,
    max_samples: Optional[int] = None,
    return_length: bool = False,
) -> Dict[str, ASVspoofDataset]:
    """
    Build train / dev / eval datasets from a kagglehub download root.

    Parameters
    ----------
    kaggle_path   : root returned by kagglehub.dataset_download(...)
    sample_rate   : target sample rate
    max_duration  : clip length in seconds
    transform     : optional waveform transform
    numpy_mode    : if True, return ASVspoofNumpyDataset instances
    max_samples   : cap dataset size per split (for fast debugging)
    return_length : include original audio length in each sample
    """
    la_root = find_dataset_root(kaggle_path)
    split_paths = build_split_paths(la_root)

    cls = ASVspoofNumpyDataset if numpy_mode else ASVspoofDataset
    datasets: Dict[str, ASVspoofDataset] = {}

    for split, paths in split_paths.items():
        datasets[split] = cls(
            audio_dir=paths["audio_dir"],
            protocol_path=paths["protocol"],
            sample_rate=sample_rate,
            max_duration=max_duration,
            transform=transform,
            max_samples=max_samples,
            return_length=return_length,
        )

    return datasets
