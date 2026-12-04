"""Gated residual latent predictor used by the Slow SVReg experiment."""

from __future__ import annotations

import math

import torch
from torch import nn

from .conv_predictor import ConvPredictor


class GatedResidualPredictor(nn.Module):
    """Predict latent change and add it to the current latent.

    The learned gate has one value per latent channel and is broadcast over the
    feature map. This is the action-free active-matter adaptation of the gated
    residual predictor in Ren et al. (2026):

        prediction = embedding + gate * delta(embedding)
    """

    def __init__(
        self,
        channels: int,
        expansion: int = 2,
        gate_init: float = 0.1,
    ):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        if not math.isfinite(float(gate_init)):
            raise ValueError("gate_init must be finite")

        self.delta_predictor = ConvPredictor(channels=channels, expansion=expansion)
        self.gate = nn.Parameter(torch.full((1, channels, 1, 1), float(gate_init)))

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.ndim != 4:
            raise ValueError(
                "GatedResidualPredictor expects (batch, channels, height, width), "
                f"got {tuple(embedding.shape)}"
            )
        delta = self.delta_predictor(embedding)
        if delta.shape != embedding.shape:
            raise ValueError(
                f"Predicted change shape {tuple(delta.shape)} does not match "
                f"embedding shape {tuple(embedding.shape)}"
            )
        return embedding + self.gate * delta
