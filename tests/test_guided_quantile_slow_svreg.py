import torch

from src.losses import GuidedQuantileSlowSVRegLoss


def fixed_objective():
    objective = GuidedQuantileSlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=0,
        quantile_coeff=1,
        num_slices=1,
        num_chunks=1,
        sample_mode="pooled",
        candidate_multiplier=2,
        bank_size=8,
    )

    def fixed_directions(channels, device):
        directions = torch.ones(channels, 1, device=device)
        objective._last_original_directions = directions
        objective._quantile_directions = directions
        return directions

    objective._sample_directions = fixed_directions
    return objective


def test_guided_quantile_loss_penalizes_two_piles():
    objective = fixed_objective()
    smooth = objective._normal_quantiles(
        8,
        device=torch.device("cpu"),
        dtype=torch.float32,
    ).unsqueeze(1)
    clumped = torch.tensor([-1.0] * 4 + [1.0] * 4).unsqueeze(1)
    context = torch.zeros_like(smooth)

    smooth_loss = objective(
        smooth,
        smooth,
        context_embedding=context,
    )["quantile_loss"]
    clumped_loss = objective(
        clumped,
        clumped,
        context_embedding=context,
    )["quantile_loss"]

    assert smooth_loss < 1e-6
    assert clumped_loss > smooth_loss


def test_guided_quantile_total_has_finite_branch_gradients():
    torch.manual_seed(15)
    objective = GuidedQuantileSlowSVRegLoss(
        sim_coeff=0,
        svreg_coeff=0,
        slow_coeff=0,
        quantile_coeff=1,
        num_slices=8,
        num_chunks=1,
        sample_mode="pooled",
        candidate_multiplier=2,
        bank_size=8,
    )
    prediction = torch.randn(8, 4, requires_grad=True)
    target = torch.randn(8, 4, requires_grad=True)

    losses = objective(
        prediction,
        target,
        context_embedding=torch.randn(8, 4),
    )
    losses["loss"].backward()

    torch.testing.assert_close(losses["guided_total_loss"], losses["loss"].detach())
    for branch in (prediction, target):
        assert branch.grad is not None
        assert torch.isfinite(branch.grad).all()
        assert torch.count_nonzero(branch.grad) > 0
