import torch
from torch import nn

from src.predictors import GatedResidualPredictor


def test_gate_is_per_channel_and_initialized_from_paper():
    predictor = GatedResidualPredictor(channels=4, gate_init=0.1)

    assert predictor.gate.shape == (1, 4, 1, 1)
    torch.testing.assert_close(predictor.gate, torch.full_like(predictor.gate, 0.1))


def test_gated_residual_equation():
    predictor = GatedResidualPredictor(channels=2, gate_init=0.25)
    predictor.delta_predictor = nn.Identity()
    embedding = torch.randn(3, 2, 4, 4)

    prediction = predictor(embedding)

    torch.testing.assert_close(prediction, 1.25 * embedding)


def test_gate_and_delta_predictor_receive_gradients():
    predictor = GatedResidualPredictor(channels=3)
    embedding = torch.randn(2, 3, 5, 5, requires_grad=True)

    predictor(embedding).square().mean().backward()

    assert predictor.gate.grad is not None
    assert torch.count_nonzero(predictor.gate.grad) > 0
    assert all(parameter.grad is not None for parameter in predictor.delta_predictor.parameters())
