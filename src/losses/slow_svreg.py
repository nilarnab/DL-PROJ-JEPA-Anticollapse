"""Slow SVReg objective adapted to active-matter latent feature maps."""

from __future__ import annotations

import math

import torch

from .svreg import SVRegLoss


class SlowSVRegLoss(SVRegLoss):
    """SVReg plus normalized slowness on a fixed subset of latent channels.

    Context and target feature maps are globally averaged before the slowness
    term is evaluated. The final ``slow_fraction`` of channels is designated as
    slow, matching the fixed last-one-eighth split used in the paper.
    """

    requires_context_embedding = True

    def __init__(
        self,
        *,
        slow_coeff: float = 0.025,
        slow_fraction: float = 0.125,
        slow_eps: float = 1e-4,
        **svreg_kwargs,
    ):
        super().__init__(**svreg_kwargs)
        if not math.isfinite(float(slow_coeff)) or float(slow_coeff) < 0:
            raise ValueError("slow_coeff must be finite and nonnegative")
        if not math.isfinite(float(slow_fraction)) or not 0 < float(slow_fraction) <= 1:
            raise ValueError("slow_fraction must be in (0, 1]")
        if not math.isfinite(float(slow_eps)) or float(slow_eps) <= 0:
            raise ValueError("slow_eps must be finite and positive")
        self.slow_coeff = float(slow_coeff)
        self.slow_fraction = float(slow_fraction)
        self.slow_eps = float(slow_eps)

    @staticmethod
    def _global_pool(embedding: torch.Tensor) -> torch.Tensor:
        embedding = embedding.float()
        if embedding.ndim < 2:
            raise ValueError(f"Expected (batch, channels, ...), got {tuple(embedding.shape)}")
        if embedding.ndim == 2:
            return embedding
        return embedding.mean(dim=tuple(range(2, embedding.ndim)))

    def _slow_loss(
        self,
        context_embedding: torch.Tensor,
        target_embedding: torch.Tensor,
    ) -> torch.Tensor:
        context = self._global_pool(context_embedding)
        target = self._global_pool(target_embedding)
        if context.shape != target.shape:
            raise ValueError(
                f"Context and target pooled shapes differ: {context.shape} vs {target.shape}"
            )
        channels = context.shape[1]
        slow_channels = max(1, int(channels * self.slow_fraction))
        context_slow = context[:, -slow_channels:]
        target_slow = target[:, -slow_channels:]

        numerator = (target_slow - context_slow).square().sum(dim=1).mean()
        estimation_sample = torch.cat((context_slow, target_slow), dim=0)
        trace_variance = estimation_sample.var(dim=0, unbiased=False).sum()
        return numerator / (2 * trace_variance + self.slow_eps)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        *,
        context_embedding: torch.Tensor,
    ):
        losses = super().forward(prediction, target)
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            slow_loss = self._slow_loss(context_embedding, target)
            total = losses["loss"] + self.slow_coeff * slow_loss
        return {
            **losses,
            "loss": total,
            "slow_loss": slow_loss,
        }
