import torch
from src.losses import VICRegLoss

def test_vicreg_returns_finite_components_and_gradients():
    prediction = torch.randn(3, 16, 4, 4, requires_grad=True)
    target = torch.randn_like(prediction)
    objective = VICRegLoss(sim_coeff=2, std_coeff=40, cov_coeff=2, num_chunks=2)
    losses = objective(prediction, target)
    assert set(losses) == {'loss', 'prediction_loss', 'variance_loss', 'covariance_loss', 'prediction_std_loss', 'target_std_loss', 'prediction_cov_loss', 'target_cov_loss'}
    assert all((torch.isfinite(value) for value in losses.values()))
    losses['loss'].backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()

def test_collapsed_embeddings_receive_variance_penalty():
    collapsed = torch.zeros(4, 8, 2, 2)
    objective = VICRegLoss(num_chunks=1)
    losses = objective(collapsed, collapsed)
    assert losses['prediction_loss'] == 0
    assert losses['variance_loss'] > 0.9
