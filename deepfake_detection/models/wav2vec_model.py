"""
wav2vec_model.py
----------------
Wav2Vec2 fine-tuning model for binary deepfake speech detection.

Architecture
------------
  Backbone : facebook/wav2vec2-base  (pre-trained self-supervised encoder)
  Head     : masked-mean-pool -> Linear(hidden_size, 256) -> ReLU
             -> Dropout -> Linear(256, 1)

  - The CNN feature extractor can be frozen via config.
  - Individual transformer layers can also be frozen.
  - Supports attention_mask for proper padded-audio handling.
  - Raw logit output for BCEWithLogitsLoss.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

logger = logging.getLogger(__name__)


class Wav2Vec2Classifier(nn.Module):
    """
    Wav2Vec2 encoder with a custom classification head for binary detection.

    Parameters
    ----------
    model_name              : HuggingFace model ID
    hidden_size             : projection size in the classification head
    dropout                 : dropout probability in the head
    freeze_feature_extractor: freeze the convolutional feature extractor layers
    freeze_transformer_layers: freeze the first N transformer blocks (0 = none)
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base",
        hidden_size: int = 256,
        dropout: float = 0.1,
        freeze_feature_extractor: bool = True,
        freeze_transformer_layers: int = 0,
    ) -> None:
        super().__init__()

        logger.info("Loading Wav2Vec2 backbone: %s", model_name)
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)

        encoder_hidden_size = self.wav2vec2.config.hidden_size  # typically 768

        # ── Freeze layers ─────────────────────────────────────────────────
        if freeze_feature_extractor:
            logger.info("Freezing Wav2Vec2 CNN feature extractor.")
            self.wav2vec2.feature_extractor._freeze_parameters()

        if freeze_transformer_layers > 0:
            logger.info(
                "Freezing first %d Wav2Vec2 transformer layers.",
                freeze_transformer_layers,
            )
            for layer in self.wav2vec2.encoder.layers[:freeze_transformer_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

        # ── Classification head ────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(encoder_hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, 1),
        )

        self._init_head()
        logger.info(
            "Wav2Vec2Classifier ready  (encoder_dim=%d, head_hidden=%d)",
            encoder_hidden_size,
            hidden_size,
        )

    # ------------------------------------------------------------------
    def forward(
        self,
        input_values: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_values   : (B, T)  normalised raw waveform
        attention_mask  : (B, T)  1 for valid, 0 for padding — optional

        Returns
        -------
        torch.Tensor  shape (B, 1)  — raw logit
        """
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask,
        )
        hidden = outputs.last_hidden_state  # (B, seq_len, hidden_size)

        if attention_mask is not None:
            output_lengths = self.wav2vec2._get_feat_extract_output_lengths(
                attention_mask.sum(dim=-1).long()
            )
            max_len = hidden.shape[1]
            output_mask = (
                torch.arange(max_len, device=hidden.device).unsqueeze(0)
                < output_lengths.unsqueeze(1)
            )
            output_mask = output_mask.unsqueeze(-1).float()  # (B, seq_len, 1)
            pooled = (
                (hidden * output_mask).sum(dim=1)
                / output_mask.sum(dim=1).clamp(min=1e-9)
            )
        else:
            pooled = hidden.mean(dim=1)

        logit = self.classifier(pooled)
        return logit

    # ------------------------------------------------------------------
    def _init_head(self) -> None:
        """Xavier / zero initialisation for the classification head."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def unfreeze_all(self) -> None:
        """Unfreeze all model parameters (call after initial warm-up epochs)."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All Wav2Vec2 parameters unfrozen.")

    def trainable_params(self) -> int:
        """Return the count of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
