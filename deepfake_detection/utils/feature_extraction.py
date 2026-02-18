"""
feature_extraction.py
---------------------
Reusable feature extractors for all three pipelines.

  - MFCCExtractor             : librosa-based MFCC + delta features -> SVM
  - MelSpectrogramExtractor   : torchaudio Mel-spectrogram -> CNN
  - Wav2Vec2FeatureProcessor  : HuggingFace processor -> Wav2Vec2

All classes are stateless callables so they can be safely used as
torch.utils.data.Dataset *transform* arguments.
"""

from __future__ import annotations

import logging
from typing import Optional

import librosa
import numpy as np
import torch
import torchaudio.transforms as T

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# MFCC Extractor  (librosa, numpy output)
# ─────────────────────────────────────────────────────────────────────────────

class MFCCExtractor:
    """
    Extract MFCC features (with optional delta and delta-delta) from a
    raw waveform numpy array.

    Parameters
    ----------
    sample_rate      : audio sample rate
    n_mfcc           : number of MFCC coefficients
    pooling          : "mean_var" -> concat mean + variance
                       "mean"    -> mean only
    use_delta        : include first-order delta features
    use_delta_delta  : include second-order delta features
    n_fft            : FFT window size (explicit for reproducibility)
    hop_length       : hop between consecutive STFT frames
    n_mels           : number of Mel filter banks for MFCC computation
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mfcc: int = 40,
        pooling: str = "mean_var",
        use_delta: bool = True,
        use_delta_delta: bool = True,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.pooling = pooling
        self.use_delta = use_delta
        self.use_delta_delta = use_delta_delta
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels

        valid = {"mean_var", "mean"}
        if pooling not in valid:
            raise ValueError(f"pooling must be one of {valid}, got '{pooling}'")

    # ------------------------------------------------------------------
    def __call__(self, waveform: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        waveform : np.ndarray  shape (T,)   float32

        Returns
        -------
        np.ndarray  shape (feature_dim,)
        """
        mfcc = librosa.feature.mfcc(
            y=waveform,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
        )  # (n_mfcc, frames)

        feature_blocks = [mfcc]
        if self.use_delta:
            feature_blocks.append(librosa.feature.delta(mfcc))
        if self.use_delta_delta:
            feature_blocks.append(librosa.feature.delta(mfcc, order=2))

        all_coeffs = np.concatenate(feature_blocks, axis=0)  # (C, frames)

        if self.pooling == "mean_var":
            feat = np.concatenate(
                [all_coeffs.mean(axis=1), all_coeffs.var(axis=1)], axis=0
            )
        else:
            feat = all_coeffs.mean(axis=1)

        return feat.astype(np.float32)

    @property
    def feature_dim(self) -> int:
        """Dimensionality of the output feature vector."""
        n_coeffs = self.n_mfcc
        if self.use_delta:
            n_coeffs += self.n_mfcc
        if self.use_delta_delta:
            n_coeffs += self.n_mfcc
        return n_coeffs * 2 if self.pooling == "mean_var" else n_coeffs


# ─────────────────────────────────────────────────────────────────────────────
# Mel Spectrogram Extractor  (torchaudio, tensor output)
# ─────────────────────────────────────────────────────────────────────────────

class MelSpectrogramExtractor:
    """
    Convert a (1, T) waveform tensor to a normalised log-Mel spectrogram.

    Output shape: (1, n_mels, time_frames)

    Parameters
    ----------
    sample_rate : audio sample rate
    n_mels      : number of Mel filter banks
    n_fft       : FFT window size
    hop_length  : hop between consecutive frames
    f_min       : minimum frequency
    f_max       : maximum frequency (None -> sr/2)
    normalize   : apply per-sample mean/std normalisation
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: int = 256,
        f_min: float = 0.0,
        f_max: Optional[float] = 8000.0,
        normalize: bool = True,
    ) -> None:
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
        )
        self.db_transform = T.AmplitudeToDB(stype="power", top_db=80)
        self.normalize = normalize

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        waveform : torch.Tensor  shape (1, T)

        Returns
        -------
        torch.Tensor  shape (1, n_mels, T')  — normalised log-Mel spectrogram
        """
        mel = self.mel_transform(waveform)     # (1, n_mels, T')
        log_mel = self.db_transform(mel)       # convert to dB scale
        if self.normalize:
            mean = log_mel.mean()
            std = log_mel.std().clamp(min=1e-6)
            log_mel = (log_mel - mean) / std
        return log_mel


# ─────────────────────────────────────────────────────────────────────────────
# Wav2Vec2 Processor Wrapper
# ─────────────────────────────────────────────────────────────────────────────

class Wav2Vec2FeatureProcessor:
    """
    Wrap the HuggingFace Wav2Vec2 feature normalisation for use as a
    Dataset transform.

    Normalises the raw waveform to zero-mean, unit-variance and returns a
    float32 tensor of shape (T,).

    Parameters
    ----------
    model_name  : HuggingFace model identifier
    sample_rate : audio sample rate (must be 16 kHz for wav2vec2-base)
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        sample_rate: int = 16_000,
    ) -> None:
        from transformers import Wav2Vec2Processor  # lazy import

        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.sample_rate = sample_rate

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        waveform : torch.Tensor  shape (1, T) or (T,)

        Returns
        -------
        torch.Tensor  shape (T,)  — normalised input_values
        """
        audio = waveform.squeeze().cpu().numpy()  # (T,)
        inputs = self.processor(
            audio,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=False,
        )
        return inputs.input_values.squeeze(0)  # (T,)
