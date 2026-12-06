"""Guided random-direction sampling for an SVReg ablation."""

from __future__ import annotations

from numbers import Integral

import torch
from torch.nn import functional as F

from .svreg import SVRegLoss


class GuidedSVRegLoss(SVRegLoss):
    """Select the lowest-bank-STD slices from a larger random candidate set."""

    def __init__(
        self,
        *,
        candidate_multiplier: int = 8,
        bank_size: int = 256,
        **svreg_kwargs,
    ):
        super().__init__(**svreg_kwargs)
        if (
            isinstance(candidate_multiplier, bool)
            or not isinstance(candidate_multiplier, Integral)
            or candidate_multiplier < 2
        ):
            raise ValueError("candidate_multiplier must be an integer of at least 2")
        if isinstance(bank_size, bool) or not isinstance(bank_size, Integral) or bank_size < 2:
            raise ValueError("bank_size must be an integer of at least 2")
        if self.sample_mode != "pooled":
            raise ValueError("guided SVReg requires sample_mode='pooled'")

        self.candidate_multiplier = int(candidate_multiplier)
        self.bank_size = int(bank_size)
        self.register_buffer("_embedding_bank", torch.empty(0), persistent=False)
        self._bank_pointer = 0
        self._bank_count = 0
        self._last_original_directions: torch.Tensor | None = None

    @torch.no_grad()
    def _update_bank(self, samples: torch.Tensor) -> None:
        samples = samples.detach().float()
        channels = samples.shape[1]
        if self._embedding_bank.numel() == 0:
            self._embedding_bank = torch.empty(
                self.bank_size,
                channels,
                device=samples.device,
                dtype=torch.float32,
            )
        if channels != self._embedding_bank.shape[1]:
            raise ValueError("Embedding dimension changed while filling the SVReg bank")
        if samples.shape[0] >= self.bank_size:
            self._embedding_bank.copy_(samples[-self.bank_size :])
            self._bank_pointer = 0
            self._bank_count = self.bank_size
            return

        first = min(samples.shape[0], self.bank_size - self._bank_pointer)
        self._embedding_bank[self._bank_pointer : self._bank_pointer + first].copy_(
            samples[:first]
        )
        remaining = samples.shape[0] - first
        if remaining:
            self._embedding_bank[:remaining].copy_(samples[first:])
        self._bank_pointer = (self._bank_pointer + samples.shape[0]) % self.bank_size
        self._bank_count = min(self.bank_size, self._bank_count + samples.shape[0])

    def _sample_directions(self, channels: int, device: torch.device) -> torch.Tensor:
        candidate_count = self.num_slices * self.candidate_multiplier
        candidates = torch.randn(
            channels,
            candidate_count,
            device=device,
            dtype=torch.float32,
        )
        candidates = F.normalize(candidates, p=2, dim=0)
        self._last_original_directions = candidates[:, : self.num_slices]
        if self._bank_count < self.bank_size:
            return self._last_original_directions

        with torch.no_grad():
            bank_projections = self._embedding_bank @ candidates
            bank_std = torch.sqrt(
                bank_projections.var(dim=0, unbiased=False) + self.eps
            )
            selected = torch.topk(
                bank_std,
                k=self.num_slices,
                largest=False,
                sorted=False,
            ).indices
        return candidates[:, selected]

    def forward(self, prediction: torch.Tensor, target: torch.Tensor):
        losses = super().forward(prediction, target)
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction_samples = self._as_samples(prediction)
            target_samples = self._as_samples(target)
            if (
                self._last_original_directions is None
                or self._last_permutation is None
                or self._last_chunk_count is None
            ):
                raise RuntimeError("Guided SVReg did not retain its comparison samples")
            original_projections = target_samples @ self._last_original_directions
            original_std = torch.sqrt(
                original_projections.var(dim=0, unbiased=False) + self.eps
            )
            guided_std = torch.sqrt(
                self.last_target_projections.var(dim=0, unbiased=False) + self.eps
            )
            original_count = (original_std < self.variance_target).sum().float()
            guided_count = (guided_std < self.variance_target).sum().float()
            # This is a diagnostic counterfactual only. It uses the first
            # num_slices random candidates with exactly the same samples,
            # permutation, and chunks as the guided loss, but receives no
            # gradients and therefore cannot alter training.
            with torch.no_grad():
                original_prediction_svreg = self._chunked_projected_penalty(
                    prediction_samples,
                    self._last_original_directions,
                    self._last_permutation,
                    self._last_chunk_count,
                )
                original_target_svreg = self._chunked_projected_penalty(
                    target_samples,
                    self._last_original_directions,
                    self._last_permutation,
                    self._last_chunk_count,
                )
                original_svreg = (
                    original_prediction_svreg + original_target_svreg
                ) / 2
                original_total = (
                    self.sim_coeff * losses["prediction_loss"].detach()
                    + self.svreg_coeff * original_svreg
                )
            if self.training:
                self._update_bank(target_samples)
        return {
            **losses,
            "guided_total_loss": losses["loss"].detach(),
            "original_total_loss": original_total,
            "original_svreg_loss": original_svreg,
            "original_prediction_svreg_loss": original_prediction_svreg,
            "original_target_svreg_loss": original_target_svreg,
            "original_below_floor_count": original_count,
            "guided_below_floor_count": guided_count,
        }
