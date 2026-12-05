import pytest
import torch

from src.losses import SlowSVRegLoss


def test_slow_loss_uses_only_the_final_fraction_of_channels():
    objective = SlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=1,
        slow_fraction=0.25,
        num_slices=4,
        num_chunks=1,
        sample_mode="pooled",
    )
    context = torch.zeros(4, 8, 2, 2)
    target = context.clone()
    target[:, :6] = 100

    losses = objective(target, target, context_embedding=context)

    torch.testing.assert_close(losses["slow_loss"], torch.tensor(0.0))


def test_normalized_slow_loss_is_invariant_to_global_scale():
    torch.manual_seed(4)
    objective = SlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=1,
        slow_fraction=0.5,
        slow_eps=1e-12,
        num_slices=4,
        num_chunks=1,
        sample_mode="pooled",
    )
    context = torch.randn(6, 4)
    target = context + 0.2 * torch.randn(6, 4)

    original = objective(target, target, context_embedding=context)["slow_loss"]
    scaled = objective(10 * target, 10 * target, context_embedding=10 * context)["slow_loss"]

    torch.testing.assert_close(original, scaled)


def test_total_adds_weighted_slow_penalty_and_backpropagates_to_context():
    torch.manual_seed(7)
    objective = SlowSVRegLoss(
        sim_coeff=2,
        svreg_coeff=3,
        slow_coeff=5,
        slow_fraction=0.5,
        num_slices=8,
        num_chunks=1,
        sample_mode="pooled",
    )
    context = torch.randn(5, 4, 2, 2, requires_grad=True)
    prediction = torch.randn(5, 4, 2, 2, requires_grad=True)
    target = torch.randn(5, 4, 2, 2, requires_grad=True)

    losses = objective(prediction, target, context_embedding=context)
    expected = 2 * losses["prediction_loss"] + 3 * losses["svreg_loss"] + 5 * losses["slow_loss"]
    torch.testing.assert_close(losses["loss"], expected)
    losses["loss"].backward()

    for tensor in (context, prediction, target):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"slow_coeff": -1},
        {"slow_fraction": 0},
        {"slow_fraction": 1.1},
        {"slow_eps": 0},
    ],
)
def test_invalid_slow_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SlowSVRegLoss(**kwargs)
