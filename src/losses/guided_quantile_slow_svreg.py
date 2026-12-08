"""Guided Slow SVReg with sliced quantile-shape regularization."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .guided_slow_svreg import GuidedSlowSVRegLoss


class GuidedQuantileSlowSVRegLoss(GuidedSlowSVRegLoss):
    """Apply quantile matching to the directions selected by guided SVReg."""

    def __init__(
        self,
        *,
        quantile_coeff: float = 1.0,
        quantile_eps: float = 1e-4,
        **guided_slow_svreg_kwargs,
    ):
        super().__init__(**guided_slow_svreg_kwargs)
        if not math.isfinite(float(quantile_coeff)) or float(quantile_coeff) < 0:
            raise ValueError("quantile_coeff must be finite and nonnegative")
        if not math.isfinite(float(quantile_eps)) or float(quantile_eps) <= 0:
            raise ValueError("quantile_eps must be finite and positive")
        self.quantile_coeff = float(quantile_coeff)
        self.quantile_eps = float(quantile_eps)
        self._quantile_directions: torch.Tensor | None = None

    def _sample_directions(self, channels: int, device: torch.device) -> torch.Tensor:
        directions = super()._sample_directions(channels, device)
        self._quantile_directions = directions
        return directions

    @staticmethod
    def _normal_quantiles(
        sample_count: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        probabilities = (
            torch.arange(sample_count, device=device, dtype=dtype) + 0.5
        ) / sample_count
        quantiles = math.sqrt(2.0) * torch.erfinv(2 * probabilities - 1)
        quantiles = quantiles - quantiles.mean()
        return quantiles / torch.sqrt(quantiles.var(unbiased=False))

    def _quantile_shape_loss(
        self,
        samples: torch.Tensor,
        directions: torch.Tensor,
    ) -> torch.Tensor:
        projections = samples @ directions
        centered = projections - projections.mean(dim=0, keepdim=True)
        std = torch.sqrt(centered.var(dim=0, unbiased=False, keepdim=True) + self.quantile_eps)
        ordered = (centered / std).sort(dim=0).values
        reference = self._normal_quantiles(
            samples.shape[0],
            device=samples.device,
            dtype=samples.dtype,
        ).unsqueeze(1)
        return F.mse_loss(ordered, reference.expand_as(ordered))

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        context_embedding: torch.Tensor,
    ):
        losses = super().forward(
            prediction,
            target,
            context_embedding=context_embedding,
        )
        directions = self._quantile_directions
        original_directions = self._last_original_directions
        if directions is None or original_directions is None:
            raise RuntimeError("Guided SVReg did not retain its sampled directions")

        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction_samples = self._as_samples(prediction)
            target_samples = self._as_samples(target)
            prediction_quantile = self._quantile_shape_loss(
                prediction_samples,
                directions,
            )
            target_quantile = self._quantile_shape_loss(target_samples, directions)
            quantile_loss = (prediction_quantile + target_quantile) / 2
            total = losses["loss"] + self.quantile_coeff * quantile_loss

            with torch.no_grad():
                original_prediction_quantile = self._quantile_shape_loss(
                    prediction_samples,
                    original_directions,
                )
                original_target_quantile = self._quantile_shape_loss(
                    target_samples,
                    original_directions,
                )
                original_quantile = (
                    original_prediction_quantile + original_target_quantile
                ) / 2
                original_total = (
                    losses["original_total_loss"]
                    + self.quantile_coeff * original_quantile
                )

        return {
            **losses,
            "loss": total,
            "guided_total_loss": total.detach(),
            "original_total_loss": original_total,
            "quantile_loss": quantile_loss,
            "prediction_quantile_loss": prediction_quantile,
            "target_quantile_loss": target_quantile,
            "original_quantile_loss": original_quantile,
        }
