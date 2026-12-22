"""Synthetic tests for the global SIGReg loss and configuration integration."""
import math
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.losses.sigreg import SIGRegLoss
from train_sigreg import build_objective


# 1. Verify global flattening, projection shapes, and unit directions.
def test_projection_shapes():
    objective = SIGRegLoss(num_slices=7)
    x = objective.flatten_embeddings(torch.ones(8, 3, 4, 4))
    A = objective.random_directions(x)
    assert x.shape == (8, 48)
    assert A.shape == (48, 7)
    torch.testing.assert_close(A.norm(dim=0), torch.ones(7))
    assert objective.project(x, A).shape == (8, 7)


# 2. Verify the collapsed penalty against an independent trapezoid sum.
def test_collapsed_embeddings():
    x = torch.zeros(8, 4, 2, 2)
    losses = SIGRegLoss(num_slices=8)(x, x)
    weights = [math.exp(-0.5 * (-4 + 0.5*i)**2) for i in range(17)]
    values = [w * (1-w)**2 for w in weights]
    expected = 0.5 * sum((a+b)/2 for a, b in zip(values, values[1:]))
    torch.testing.assert_close(losses["prediction_loss"], torch.tensor(0.0))
    torch.testing.assert_close(losses["sigreg_loss"], torch.tensor(expected))
    torch.testing.assert_close(losses["loss"], torch.tensor(expected))


# 3. Compare standard Gaussian and collapsed samples.
def test_gaussian_samples_have_lower_penalty():
    torch.manual_seed(42)
    x = torch.randn(512, 16)
    objective = SIGRegLoss(num_slices=32)
    healthy = objective(x, x)["sigreg_loss"]
    collapsed = objective(torch.zeros_like(x), torch.zeros_like(x))["sigreg_loss"]
    assert healthy < collapsed


# 4. Check both branches receive finite, nonzero regularizer gradients.
def test_regularizer_gradients_under_autocast():
    torch.manual_seed(42)
    x = torch.randn(8, 4, 2, 2).requires_grad_()
    y = torch.randn(8, 4, 2, 2).requires_grad_()
    objective = SIGRegLoss(sim_coeff=0, num_slices=8)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        losses = objective(x, y)
    losses["loss"].backward()
    for value in losses.values():
        assert value.dtype == torch.float32 and torch.isfinite(value)
    for branch in (x, y):
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()
        assert torch.count_nonzero(branch.grad) > 0


# 5. Verify objective coefficients with identical random directions.
def test_loss_combination():
    x, y = torch.randn(8, 4), torch.randn(8, 4)
    objective = SIGRegLoss(sim_coeff=3, bcs_coeff=7, num_slices=8)
    losses = objective(x, y)
    torch.testing.assert_close(losses["prediction_loss"], (x-y).square().mean())
    torch.testing.assert_close(losses["loss"], 3*losses["prediction_loss"] + 7*losses["sigreg_loss"])


# 6. Verify SIGReg uses the existing course YAML and dot-list overrides.
def test_objective_configuration(monkeypatch):
    monkeypatch.setenv("USER", "sigreg-test")
    config_path = Path(__file__).resolve().parents[1] / "train_activematter_fall26.yaml"
    objective = build_objective(load_config(config_path))
    assert isinstance(objective, SIGRegLoss)
    assert objective.bcs_coeff == 1 and objective.num_slices == 1024
    config = load_config(config_path, ["train.bcs_coeff=3", "train.num_slices=16"])
    objective = build_objective(config)
    assert objective.bcs_coeff == 3 and objective.num_slices == 16


# 7. Reject invalid shapes and settings.
@pytest.mark.parametrize("kwargs", [{"num_slices": 0}, {"bcs_coeff": -1}, {"sim_coeff": float("nan")}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        SIGRegLoss(**kwargs)


def test_shape_mismatch():
    with pytest.raises(ValueError, match="same shape"):
        SIGRegLoss(num_slices=8)(torch.zeros(2, 3), torch.zeros(2, 1))
