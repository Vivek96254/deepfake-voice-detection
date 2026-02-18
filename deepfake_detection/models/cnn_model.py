"""
cnn_model.py
------------
Convolutional Neural Network operating on log-Mel spectrograms for
binary deepfake speech detection.

Architecture
------------
  Input: (B, 1, n_mels, T)  — log-Mel spectrogram

  N x ConvBlock:
    Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d(2, 2)

  SpatialDropout2d  (between conv blocks)
  Global Average Pooling   -> (B, C_last)
  Dropout
  FC(C_last -> 1)           — raw logit for BCEWithLogitsLoss
"""

from __future__ import annotations

import logging
from typing import List, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Building block
# ─────────────────────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Single convolutional block: Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool_size: int = 2,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ─────────────────────────────────────────────────────────────────────────────
# CNN Model
# ─────────────────────────────────────────────────────────────────────────────

class MelSpectrogramCNN(nn.Module):
    """
    N-block CNN for log-Mel spectrogram classification.

    Parameters
    ----------
    conv_channels   : list of output channel sizes for each ConvBlock
    dropout         : dropout probability before the final FC layer
    spatial_dropout : Dropout2d probability between conv blocks (0 = disabled)
    n_classes       : 1 for binary classification with BCEWithLogitsLoss
    """

    def __init__(
        self,
        conv_channels: Optional[List[int]] = None,
        dropout: float = 0.3,
        spatial_dropout: float = 0.1,
        n_classes: int = 1,
    ) -> None:
        super().__init__()

        if conv_channels is None:
            conv_channels = [32, 64, 128, 256]

        channel_pairs = list(zip([1] + conv_channels[:-1], conv_channels))
        self.conv_blocks = nn.ModuleList(
            [ConvBlock(in_ch, out_ch) for in_ch, out_ch in channel_pairs]
        )

        self.spatial_dropout = (
            nn.Dropout2d(p=spatial_dropout)
            if spatial_dropout > 0
            else None
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(conv_channels[-1], n_classes),
        )

        self._init_weights()
        logger.info(
            "MelSpectrogramCNN initialised  (channels=%s, dropout=%.2f, "
            "spatial_dropout=%.2f)",
            conv_channels,
            dropout,
            spatial_dropout,
        )

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor  shape (B, 1, n_mels, T)

        Returns
        -------
        torch.Tensor  shape (B, 1)  — raw logit
        """
        for block in self.conv_blocks:
            x = block(x)
            if self.spatial_dropout is not None:
                x = self.spatial_dropout(x)

        x = self.gap(x)              # (B, C, 1, 1)
        x = x.flatten(start_dim=1)   # (B, C)
        x = self.classifier(x)       # (B, 1)
        return x

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        """Kaiming initialisation for Conv layers; zeros for biases."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
