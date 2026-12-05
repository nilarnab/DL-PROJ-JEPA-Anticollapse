"""Composition of the baseline encoder and latent predictor."""

from __future__ import annotations

from torch import nn

from src.encoders import ConvEncoder
from src.predictors import ConvPredictor, GatedResidualPredictor


class JEPA(nn.Module):
    def __init__(self, encoder: nn.Module, predictor: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor

    def forward(self, context, target):
        context_embedding = self.encoder(context)
        target_embedding = self.encoder(target)
        prediction = self.predictor(context_embedding)
        return {
            "context_embedding": context_embedding,
            "target_embedding": target_embedding,
            "prediction": prediction,
        }

    def encode(self, inputs):
        return self.encoder(inputs)


def build_baseline_jepa(config) -> JEPA:
    encoder = ConvEncoder(
        in_channels=int(config.dataset.num_chans),
        dims=list(config.model.dims),
        num_res_blocks=list(config.model.num_res_blocks),
        num_frames=int(config.dataset.num_frames),
    )
    predictor = ConvPredictor(channels=encoder.output_dim)
    return JEPA(encoder=encoder, predictor=predictor)


def build_slow_svreg_jepa(config) -> JEPA:
    """Build the baseline encoder with the Slow SVReg gated predictor."""
    encoder = ConvEncoder(
        in_channels=int(config.dataset.num_chans),
        dims=list(config.model.dims),
        num_res_blocks=list(config.model.num_res_blocks),
        num_frames=int(config.dataset.num_frames),
    )
    predictor = GatedResidualPredictor(
        channels=encoder.output_dim,
        gate_init=float(config.train.get("gate_init", 0.1)),
    )
    return JEPA(encoder=encoder, predictor=predictor)


def build_jepa(config) -> JEPA:
    """Reconstruct the architecture selected by a saved experiment config."""
    predictor_name = str(config.model.get("predictor", "conv")).lower()
    if predictor_name == "conv":
        return build_baseline_jepa(config)
    if predictor_name == "gated_residual":
        return build_slow_svreg_jepa(config)
    raise ValueError(
        f"Unknown model.predictor={predictor_name!r}; choose conv or gated_residual"
    )
