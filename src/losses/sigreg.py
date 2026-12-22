"""Global SIGReg for the Active Matter JEPA.

Each complete latent map is a sample. Fresh random unit directions are shared
by the prediction and target. The weighted characteristic-function discrepancy
is evaluated on 17 frequencies and averaged over directions and branches.
"""

import math
from numbers import Integral
import torch
from torch import nn
from torch.nn import functional as F


class SIGRegLoss(nn.Module):

    # 1. Initialize hyperparameters
    def __init__(
        self,
        sim_coeff=2.0,
        bcs_coeff=1.0,
        num_slices=1024
    ):
        super().__init__()

        # 1.1 Validate statistical settings before training.
        for name, value in (("sim_coeff", sim_coeff), ("bcs_coeff", bcs_coeff)):
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if isinstance(num_slices, bool) or not isinstance(num_slices, Integral) or num_slices < 1:
            raise ValueError("num_slices must be a positive integer")

        self.sim_coeff = float(sim_coeff)
        self.bcs_coeff = float(bcs_coeff)
        self.num_slices = int(num_slices)

    # 2. Flatten embeddings
    def flatten_embeddings(self, z):

        return z.flatten(start_dim=1)

    # 3. Generate random unit directions
    def random_directions(self, z):

        A = torch.randn(
            z.shape[1],
            self.num_slices,
            device=z.device,
            dtype=z.dtype
        )

        A = F.normalize(A, dim=0)

        return A

    # 4. Project embeddings
    def project(self, z, A):

        return z @ A

    # 5. Measure Gaussianity
    def epps_pulley(self, projections):

        # 5.1 Define evaluation frequencies
        t = torch.linspace(
            -4, 4, 17,
            device=projections.device,
            dtype=projections.dtype
        )

        # 5.2 Reference Gaussian characteristic function
        gaussian = torch.exp(-0.5 * t**2)

        # 5.3 Multiply projections by frequencies
        u = projections.unsqueeze(-1) * t

        # 5.4 Empirical characteristic function
        real = u.cos().mean(dim=0)
        imag = u.sin().mean(dim=0)

        # 5.5 Squared discrepancy
        error = (real - gaussian)**2 + imag**2

        # 5.6 Weighted numerical integration
        loss = torch.trapezoid(
            gaussian * error, t, dim=-1
        )

        # 5.7 Average over projection directions
        return loss.mean()

    # 6. Calculate total training loss
    def forward(self, prediction, target):

        # 6.1 Check shapes and calculate prediction MSE.
        if prediction.shape != target.shape:
            raise ValueError("Prediction and target must have the same shape")
        if prediction.ndim < 2 or prediction.numel() == 0:
            raise ValueError("Expected nonempty batched embeddings")

        pred_loss = F.mse_loss(
            prediction.float(),
            target.float()
        )

        # 6.2 Keep SIGReg calculations in float32
        with torch.autocast(
            device_type=prediction.device.type,
            enabled=False
        ):

            # 6.3 Flatten embeddings
            x = self.flatten_embeddings(
                prediction
            ).float()

            y = self.flatten_embeddings(
                target
            ).float()

            # 6.4 Generate random directions
            A = self.random_directions(x)

            # 6.5 Project embeddings
            p_x = self.project(x, A)
            p_y = self.project(y, A)

            # 6.6 Compute SIGReg loss
            reg_loss = (
                self.epps_pulley(p_x)
                + self.epps_pulley(p_y)
            ) / 2

        # 6.7 Combine the two objectives
        loss = (
            self.sim_coeff * pred_loss
            + self.bcs_coeff * reg_loss
        )

        # 6.8 Return the shared Trainer interface.
        return {
            "loss": loss,
            "prediction_loss": pred_loss,
            "sigreg_loss": reg_loss
        }
