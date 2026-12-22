from __future__ import annotations
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F

def _flatten_samples(embedding):
    if embedding.ndim < 3:
        raise ValueError(f'Expected (batch, channels, ...), got {tuple(embedding.shape)}')
    order = (0,) + tuple(range(2, embedding.ndim)) + (1,)
    return embedding.permute(order).reshape(-1, embedding.shape[1])

def _off_diagonal(matrix):
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError('Covariance matrix must be square')
    if rows == 1:
        return matrix.new_empty(0)
    return matrix.flatten()[:-1].view(rows - 1, rows + 1)[:, 1:].flatten()

class VICRegLoss(nn.Module):

    def __init__(self, sim_coeff=2.0, std_coeff=40.0, cov_coeff=2.0, num_chunks=5, variance_target=1.0, eps=0.0001):
        super().__init__()
        self.sim_coeff = float(sim_coeff)
        self.std_coeff = float(std_coeff)
        self.cov_coeff = float(cov_coeff)
        self.num_chunks = max(1, int(num_chunks))
        self.variance_target = float(variance_target)
        self.eps = float(eps)

    def _chunk_loss(self, prediction, target):
        prediction_loss = F.mse_loss(prediction, target)
        pred_centered = prediction.float() - prediction.float().mean(dim=0)
        target_centered = target.float() - target.float().mean(dim=0)
        pred_std = torch.sqrt(pred_centered.var(dim=0, unbiased=False) + self.eps)
        target_std = torch.sqrt(target_centered.var(dim=0, unbiased=False) + self.eps)
        variance_prediction = F.relu(self.variance_target - pred_std).mean() / 2
        variance_target = F.relu(self.variance_target - target_std).mean() / 2
        variance_loss = variance_prediction + variance_target
        sample_count = prediction.shape[0]
        denominator = max(1, sample_count - 1)
        pred_covariance = pred_centered.T @ pred_centered / denominator
        target_covariance = target_centered.T @ target_centered / denominator
        channels = prediction.shape[1]
        covariance_prediction = _off_diagonal(pred_covariance).square().sum() / channels
        covariance_target = _off_diagonal(target_covariance).square().sum() / channels
        covariance_loss = covariance_prediction + covariance_target
        total = self.sim_coeff * prediction_loss + self.std_coeff * variance_loss + self.cov_coeff * covariance_loss
        return {'loss': total, 'prediction_loss': prediction_loss, 'variance_loss': variance_loss, 'covariance_loss': covariance_loss, 'prediction_std_loss': variance_prediction, 'target_std_loss': variance_target, 'prediction_cov_loss': covariance_prediction, 'target_cov_loss': covariance_target}

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError(f'Prediction and target shapes differ: {prediction.shape} vs {target.shape}')
        prediction = _flatten_samples(prediction)
        target = _flatten_samples(target)
        permutation = torch.randperm(prediction.shape[0], device=prediction.device)
        prediction_chunks = prediction[permutation].chunk(self.num_chunks, dim=0)
        target_chunks = target[permutation].chunk(self.num_chunks, dim=0)
        aggregate = defaultdict(list)
        for prediction_chunk, target_chunk in zip(prediction_chunks, target_chunks, strict=True):
            for name, value in self._chunk_loss(prediction_chunk, target_chunk).items():
                aggregate[name].append(value)
        return {name: torch.stack(values).mean() for name, values in aggregate.items()}
