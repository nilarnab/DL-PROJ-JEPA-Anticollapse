import pytest
import torch

from src.losses import GuidedSVRegLoss


def test_guided_sampling_uses_recent_target_bank_and_improves_bank_hardness():
    torch.manual_seed(21)
    objective = GuidedSVRegLoss(
        num_slices=8,
        num_chunks=1,
        sample_mode="pooled",
        candidate_multiplier=4,
        bank_size=8,
    )
    target = torch.randn(8, 6)

    warmup = objective(target, target)
    assert objective._bank_count == 8
    torch.testing.assert_close(
        warmup["original_below_floor_count"],
        warmup["guided_below_floor_count"],
    )

    guided = objective(target, target)
    assert guided["guided_below_floor_count"] >= guided["original_below_floor_count"]
    assert objective.last_target_projections.shape == (8, 8)


def test_validation_does_not_update_guided_embedding_bank():
    objective = GuidedSVRegLoss(
        num_slices=4,
        num_chunks=1,
        sample_mode="pooled",
        candidate_multiplier=2,
        bank_size=8,
    )
    objective.eval()
    values = torch.randn(4, 3)

    objective(values, values)

    assert objective._bank_count == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"candidate_multiplier": 1, "bank_size": 8, "sample_mode": "pooled"},
        {"candidate_multiplier": 2, "bank_size": 0, "sample_mode": "pooled"},
        {"candidate_multiplier": 2, "bank_size": 8, "sample_mode": "spatial"},
    ],
)
def test_invalid_guided_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        GuidedSVRegLoss(**kwargs)
