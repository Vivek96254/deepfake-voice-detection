"""
audio_processing.py
-------------------
Low-level audio I/O and pre-processing utilities shared across all pipelines.

All waveforms are returned as 1-D float32 tensors normalised to [-1, 1].
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T

logger = logging.getLogger(__name__)

_RESAMPLER_CACHE: Dict[Tuple[int, int], T.Resample] = {}


def load_audio(
    path: str | Path,
    target_sr: int = 16_000,
    mono: bool = True,
) -> Tuple[torch.Tensor, int]:
    """
    Load an audio file and optionally resample to *target_sr*.

    Returns
    -------
    waveform : torch.Tensor  shape (1, T)
    sample_rate : int
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        waveform, sr = torchaudio.load(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to load audio file {path}: {exc}") from exc

    if mono and waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sr != target_sr:
        key = (sr, target_sr)
        if key not in _RESAMPLER_CACHE:
            _RESAMPLER_CACHE[key] = T.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = _RESAMPLER_CACHE[key](waveform)
        sr = target_sr

    return waveform, sr


def pad_or_truncate(
    waveform: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """
    Pad (zero-pad at end) or truncate a waveform to *target_length* samples.

    Parameters
    ----------
    waveform : torch.Tensor  shape (1, T) or (T,)
    target_length : int      desired number of samples

    Returns
    -------
    torch.Tensor  same number of dimensions as input, length == target_length
    """
    squeeze = waveform.dim() == 1
    if squeeze:
        waveform = waveform.unsqueeze(0)

    current = waveform.shape[-1]
    if current >= target_length:
        waveform = waveform[..., :target_length]
    else:
        pad_amount = target_length - current
        waveform = torch.nn.functional.pad(waveform, (0, pad_amount))

    return waveform.squeeze(0) if squeeze else waveform


def load_and_preprocess(
    path: str | Path,
    target_sr: int = 16_000,
    max_duration: float = 4.0,
) -> torch.Tensor:
    """
    Convenience wrapper: load -> resample -> pad/truncate -> return (1, T) tensor.
    """
    target_length = int(target_sr * max_duration)
    waveform, _ = load_audio(path, target_sr=target_sr, mono=True)
    waveform = pad_or_truncate(waveform, target_length)
    return waveform


def load_and_preprocess_with_length(
    path: str | Path,
    target_sr: int = 16_000,
    max_duration: float = 4.0,
) -> Tuple[torch.Tensor, int]:
    """
    Like load_and_preprocess but also returns the original audio length
    (in samples, capped at target_length) before padding.

    Returns
    -------
    waveform : torch.Tensor  shape (1, T)
    original_length : int  number of valid (non-padded) samples
    """
    target_length = int(target_sr * max_duration)
    waveform, _ = load_audio(path, target_sr=target_sr, mono=True)
    original_length = min(waveform.shape[-1], target_length)
    waveform = pad_or_truncate(waveform, target_length)
    return waveform, original_length


def waveform_to_numpy(waveform: torch.Tensor) -> np.ndarray:
    """
    Convert a (1, T) or (T,) waveform tensor to a 1-D float32 numpy array.
    """
    arr = waveform.squeeze().cpu().numpy()
    return arr.astype(np.float32)


def compute_samples(sample_rate: int, duration: float) -> int:
    """Return number of samples for a given duration and sample rate."""
    return int(sample_rate * duration)
