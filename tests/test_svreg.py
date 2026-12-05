import math

import pytest
import torch

from src.losses import SVRegLoss


def test_collapsed_embeddings_have_the_expected_floor_penalty():
    collapsed = torch.zeros(4, 8, 2, 2)
    losses = SVRegLoss(num_slices=16)(collapsed, collapsed)
    expected = torch.tensor((1 - math.sqrt(1e-4)) ** 2)

    torch.testing.assert_close(losses["prediction_loss"], torch.tensor(0.0))
    torch.testing.assert_close(losses["svreg_loss"], expected)
    torch.testing.assert_close(losses["loss"], 40 * expected)


def test_known_projections_detect_redundancy_that_coordinate_variances_miss(monkeypatch):
    # Both matrices have variance 1/4 in each coordinate. Only the first has a
    # collapsed difference direction, which an axis-only variance floor misses.
    redundant = torch.tensor([[-0.5, -0.5], [-0.5, -0.5], [0.5, 0.5], [0.5, 0.5]])
    independent = torch.tensor([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
    directions = torch.tensor([[1.0, 0.0, 2**-0.5], [0.0, 1.0, -(2**-0.5)]])
    objective = SVRegLoss(sim_coeff=3, svreg_coeff=7, num_slices=3, num_chunks=1)
    monkeypatch.setattr(objective, "_sample_directions", lambda channels, device: directions.to(device))

    losses = objective(redundant, independent)

    axis_penalty = (1 - math.sqrt(0.25 + 1e-4)) ** 2
    collapsed_penalty = (1 - math.sqrt(1e-4)) ** 2
    expected_prediction = (2 * axis_penalty + collapsed_penalty) / 3
    expected_target = axis_penalty
    expected_svreg = (expected_prediction + expected_target) / 2
    torch.testing.assert_close(losses["prediction_svreg_loss"], torch.tensor(expected_prediction))
    torch.testing.assert_close(losses["target_svreg_loss"], torch.tensor(expected_target))
    torch.testing.assert_close(losses["prediction_loss"], torch.tensor(0.25))
    torch.testing.assert_close(losses["loss"], torch.tensor(3 * 0.25 + 7 * expected_svreg))
    assert losses["prediction_svreg_loss"] > losses["target_svreg_loss"]


def test_regularizer_has_finite_gradients_on_both_nearly_constant_branches_under_autocast():
    torch.manual_seed(10)
    prediction = (1.2 + 1e-5 * torch.randn(6, 4, 2, 2)).requires_grad_()
    target = (-0.7 + 1e-5 * torch.randn(6, 4, 2, 2)).requires_grad_()
    # Remove the MSE contribution so this checks the regularizer's gradient paths.
    objective = SVRegLoss(sim_coeff=0, num_slices=16, num_chunks=3)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        losses = objective(prediction, target)
    losses["loss"].backward()

    assert all(value.dtype == torch.float32 and torch.isfinite(value) for value in losses.values())
    for branch in (prediction, target):
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()
        assert torch.count_nonzero(branch.grad) > 0


def test_random_slices_are_unit_length_reproducible_and_fresh(monkeypatch):
    prediction = torch.arange(36, dtype=torch.float32).reshape(3, 3, 2, 2) / 100
    target = prediction.square()
    objective = SVRegLoss(num_slices=7, num_chunks=2)
    sampled = []
    sample_directions = objective._sample_directions

    def record_directions(channels, device):
        directions = sample_directions(channels, device)
        sampled.append(directions.clone())
        return directions

    monkeypatch.setattr(objective, "_sample_directions", record_directions)
    torch.manual_seed(123)
    first = objective(prediction, target)
    torch.manual_seed(123)
    repeated = objective(prediction, target)
    objective(prediction, target)

    assert len(sampled) == 3  # One matrix per forward, shared by branches/chunks.
    torch.testing.assert_close(sampled[0].norm(dim=0), torch.ones(7))
    torch.testing.assert_close(sampled[0], sampled[1])
    assert not torch.allclose(sampled[1], sampled[2])
    for key in first:
        torch.testing.assert_close(first[key], repeated[key])


def test_pooled_mode_detects_collapse_hidden_by_spatial_variation():
    # Identical images vary across space but every image has the same mean.
    texture = torch.tensor([-2.0, -1.0, 1.0, 2.0]).reshape(1, 1, 1, 4).repeat(3, 1, 1, 1)
    spatial = SVRegLoss(num_slices=4, num_chunks=1, sample_mode="spatial")(texture, texture)
    pooled = SVRegLoss(num_slices=4, num_chunks=1, sample_mode="pooled")(texture, texture)

    torch.testing.assert_close(spatial["svreg_loss"], torch.tensor(0.0))
    torch.testing.assert_close(pooled["svreg_loss"], torch.tensor(0.9801))


@pytest.mark.parametrize("sample_count", [2, 3, 13])
def test_small_batches_never_create_singleton_variance_chunks(sample_count):
    # N=13 with torch.chunk(5) would leave a singleton; balanced splitting must not.
    values = torch.arange(sample_count * 2, dtype=torch.float32).reshape(sample_count, 2)
    losses = SVRegLoss(num_slices=4, num_chunks=5)(values, values)
    assert all(torch.isfinite(value) for value in losses.values())


def test_single_sample_is_rejected_instead_of_producing_misleading_statistics():
    with pytest.raises(ValueError, match="at least two samples"):
        SVRegLoss(sample_mode="pooled")(torch.ones(1, 4, 2, 2), torch.ones(1, 4, 2, 2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_slices": 0},
        {"eps": 0},
        {"sample_mode": "time"},
    ],
)
def test_invalid_statistical_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SVRegLoss(**kwargs)
