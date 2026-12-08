import torch

from src.losses import QuantileSlowSVRegLoss


def objective():
    value = QuantileSlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=0,
        quantile_coeff=1,
        num_slices=1,
        num_chunks=1,
        sample_mode="pooled",
    )
    def fixed_directions(channels, device):
        directions = torch.ones(channels, 1, device=device)
        value._quantile_directions = directions
        return directions

    value._sample_directions = fixed_directions
    return value


def test_quantile_loss_penalizes_two_piles_more_than_smooth_quantiles():
    loss = objective()
    smooth = loss._normal_quantiles(8, device=torch.device("cpu"), dtype=torch.float32).unsqueeze(1)
    clumped = torch.tensor([-1.0] * 4 + [1.0] * 4).unsqueeze(1)
    context = torch.zeros_like(smooth)

    smooth_loss = loss(smooth, smooth, context_embedding=context)["quantile_loss"]
    clumped_loss = loss(clumped, clumped, context_embedding=context)["quantile_loss"]

    assert smooth_loss < 1e-6
    assert clumped_loss > smooth_loss


def test_quantile_loss_has_finite_gradients_for_both_branches():
    torch.manual_seed(4)
    loss = QuantileSlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=0,
        quantile_coeff=1,
        num_slices=16,
        num_chunks=1,
        sample_mode="pooled",
    )
    prediction = torch.randn(8, 4, requires_grad=True)
    target = torch.randn(8, 4, requires_grad=True)
    context = torch.randn(8, 4)

    losses = loss(prediction, target, context_embedding=context)
    losses["loss"].backward()

    for branch in (prediction, target):
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()
        assert torch.count_nonzero(branch.grad) > 0
