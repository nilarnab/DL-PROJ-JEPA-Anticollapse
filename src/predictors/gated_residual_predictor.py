from __future__ import annotations
import math
import torch
from torch import nn
from .conv_predictor import ConvPredictor

class GatedResidualPredictor(nn.Module):

    def __init__(self, channels, expansion=2, gate_init=0.1):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be positive')
        if not math.isfinite(float(gate_init)):
            raise ValueError('gate_init must be finite')
        self.delta_predictor = ConvPredictor(channels=channels, expansion=expansion)
        self.gate = nn.Parameter(torch.full((1, channels, 1, 1), float(gate_init)))

    def forward(self, embedding):
        if embedding.ndim != 4:
            raise ValueError(f'GatedResidualPredictor expects (batch, channels, height, width), got {tuple(embedding.shape)}')
        delta = self.delta_predictor(embedding)
        if delta.shape != embedding.shape:
            raise ValueError(f'Predicted change shape {tuple(delta.shape)} does not match embedding shape {tuple(embedding.shape)}')
        return embedding + self.gate * delta
