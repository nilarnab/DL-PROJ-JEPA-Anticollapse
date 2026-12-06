"""Sliced variance regularization for the active-matter JEPA.

SVReg floors the standard deviation of random one-dimensional projections. It
does not match a Gaussian distribution, decorrelate coordinates, or detach the
target branch. The default spatial sampling follows the VICReg baseline's
choice of treating each spatial position as a sample.

Method reference: Ren et al., "The Content-Geometry Tradeoff in World Models:
When JEPA Learns Latent Maps" (2026), https://agenticlearning.ai/content-geometry-tradeoff/
The branch averaging, spatial sampling, and chunking are project adaptations.
"""

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F


class SVRegLoss(nn.Module):
    """Prediction MSE plus a squared variance-floor penalty on random slices.

    ``sample_mode='spatial'`` turns ``(B, C, ...)`` into ``(B * positions, C)``.
    ``sample_mode='pooled'`` averages the positions first, yielding ``(B, C)``;
    this is an explicit ablation on the representation used by the frozen probe.
    Statistics use population variance in float32, including under autocast.

    A single fresh set of unit directions is shared by both branches and all
    chunks in a forward pass. Branch penalties and chunk penalties are averaged,
    so ``svreg_coeff`` weights their mean rather than their sum. Prediction MSE
    is computed over the complete, unpooled tensors.
    """

    def __init__(
        self,
        sim_coeff: float = 2.0,
        svreg_coeff: float = 40.0,
        num_slices: int = 1024,
        num_chunks: int = 5,
        variance_target: float = 1.0,
        eps: float = 1e-4,
        sample_mode: str = "spatial",
    ):
        super().__init__()
        for name, value in (("sim_coeff", sim_coeff), ("svreg_coeff", svreg_coeff)):
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name, value in (("num_slices", num_slices), ("num_chunks", num_chunks)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in (("variance_target", variance_target), ("eps", eps)):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if sample_mode not in {"spatial", "pooled"}:
            raise ValueError("sample_mode must be 'spatial' or 'pooled'")

        self.sim_coeff = float(sim_coeff)
        self.svreg_coeff = float(svreg_coeff)
        self.num_slices = int(num_slices)
        self.num_chunks = int(num_chunks)
        self.variance_target = float(variance_target)
        self.eps = float(eps)
        self.sample_mode = sample_mode
        self.last_target_projections: torch.Tensor | None = None
        self._last_permutation: torch.Tensor | None = None
        self._last_chunk_count: int | None = None

    def _as_samples(self, embedding: torch.Tensor) -> torch.Tensor:
        if embedding.ndim < 2 or embedding.shape[1] < 1:
            raise ValueError(f"Expected (batch, channels, ...), got {tuple(embedding.shape)}")
        embedding = embedding.float()
        if embedding.ndim == 2:
            return embedding
        if self.sample_mode == "pooled":
            return embedding.mean(dim=tuple(range(2, embedding.ndim)))
        order = (0,) + tuple(range(2, embedding.ndim)) + (1,)
        return embedding.permute(order).reshape(-1, embedding.shape[1])

    def _sample_directions(self, channels: int, device: torch.device) -> torch.Tensor:
        directions = torch.randn(channels, self.num_slices, device=device, dtype=torch.float32)
        return F.normalize(directions, p=2, dim=0)

    def _projected_penalty(self, samples: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
        if samples.shape[0] < 2:
            raise ValueError("SVReg variance needs at least two samples per chunk")
        projections = samples @ directions
        std = torch.sqrt(projections.var(dim=0, unbiased=False) + self.eps)
        return F.relu(self.variance_target - std).square().mean()

    def _chunked_projected_penalty(
        self,
        samples: torch.Tensor,
        directions: torch.Tensor,
        permutation: torch.Tensor,
        chunk_count: int,
    ) -> torch.Tensor:
        chunks = samples[permutation].tensor_split(chunk_count, dim=0)
        return torch.stack(
            [self._projected_penalty(chunk, directions) for chunk in chunks]
        ).mean()

    def forward(self, prediction: torch.Tensor, target: torch.Tensor):
        if prediction.shape != target.shape:
            raise ValueError(
                f"Prediction and target shapes differ: {prediction.shape} vs {target.shape}"
            )

        # Casting alone does not prevent autocast from lowering matmul precision.
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction_samples = self._as_samples(prediction)
            target_samples = self._as_samples(target)
            sample_count, channels = prediction_samples.shape
            if sample_count < 2:
                raise ValueError(
                    f"SVReg needs at least two samples in {self.sample_mode!r} mode, got {sample_count}"
                )

            prediction_loss = F.mse_loss(prediction.float(), target.float())
            directions = self._sample_directions(channels, prediction.device)
            # A detached diagnostic snapshot for the optional local JSON logger.
            # It uses the same target samples and directions as this loss call.
            self.last_target_projections = (target_samples @ directions).detach()
            permutation = torch.randperm(sample_count, device=prediction.device)
            chunk_count = min(self.num_chunks, sample_count // 2)
            self._last_permutation = permutation
            self._last_chunk_count = chunk_count
            # tensor_split balances sizes; torch.chunk can leave a singleton even
            # when the requested chunk count is at most sample_count // 2.
            prediction_svreg = self._chunked_projected_penalty(
                prediction_samples, directions, permutation, chunk_count
            )
            target_svreg = self._chunked_projected_penalty(
                target_samples, directions, permutation, chunk_count
            )
            svreg = (prediction_svreg + target_svreg) / 2
            total = self.sim_coeff * prediction_loss + self.svreg_coeff * svreg

        return {
            "loss": total,
            "prediction_loss": prediction_loss,
            "svreg_loss": svreg,
            "prediction_svreg_loss": prediction_svreg,
            "target_svreg_loss": target_svreg,
        }
