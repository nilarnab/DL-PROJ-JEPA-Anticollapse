from __future__ import annotations
from copy import deepcopy
import torch
from torch import nn
from src.encoders import ConvEncoder
from src.predictors import ConvPredictor, GatedResidualPredictor

class JEPA(nn.Module):

    def __init__(self, encoder, predictor):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor

    def forward(self, context, target):
        context_embedding = self.encoder(context)
        target_embedding = self.encoder(target)
        prediction = self.predictor(context_embedding)
        return {'context_embedding': context_embedding, 'target_embedding': target_embedding, 'prediction': prediction}

    def encode(self, inputs):
        return self.encoder(inputs)

class EMAJEPA(nn.Module):

    def __init__(self, encoder, predictor, ema_decay):
        super().__init__()
        if not 0.0 <= float(ema_decay) < 1.0:
            raise ValueError('ema_decay must be in [0, 1)')
        self.encoder = encoder
        self.target_encoder = deepcopy(encoder)
        self.predictor = predictor
        self.ema_decay = float(ema_decay)
        self._freeze_target_encoder()

    def _freeze_target_encoder(self):
        self.target_encoder.requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    def forward(self, context, target):
        context_embedding = self.encoder(context)
        with torch.no_grad():
            target_embedding = self.target_encoder(target)
        prediction = self.predictor(context_embedding)
        return {'context_embedding': context_embedding, 'target_embedding': target_embedding, 'prediction': prediction}

    @torch.no_grad()
    def update_target_encoder(self):
        decay = self.ema_decay
        for target_parameter, online_parameter in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            target_parameter.mul_(decay).add_(online_parameter, alpha=1.0 - decay)
        for target_buffer, online_buffer in zip(self.target_encoder.buffers(), self.encoder.buffers(), strict=True):
            target_buffer.copy_(online_buffer)

    def encode(self, inputs):
        return self.target_encoder(inputs)

def build_baseline_jepa(config):
    encoder = ConvEncoder(in_channels=int(config.dataset.num_chans), dims=list(config.model.dims), num_res_blocks=list(config.model.num_res_blocks), num_frames=int(config.dataset.num_frames))
    predictor = ConvPredictor(channels=encoder.output_dim)
    return JEPA(encoder=encoder, predictor=predictor)

def build_slow_svreg_jepa(config):
    encoder = ConvEncoder(in_channels=int(config.dataset.num_chans), dims=list(config.model.dims), num_res_blocks=list(config.model.num_res_blocks), num_frames=int(config.dataset.num_frames))
    predictor = GatedResidualPredictor(channels=encoder.output_dim, gate_init=float(config.train.get('gate_init', 0.1)))
    return JEPA(encoder=encoder, predictor=predictor)

def build_ema_slow_svreg_jepa(config):
    encoder = ConvEncoder(in_channels=int(config.dataset.num_chans), dims=list(config.model.dims), num_res_blocks=list(config.model.num_res_blocks), num_frames=int(config.dataset.num_frames))
    predictor = GatedResidualPredictor(channels=encoder.output_dim, gate_init=float(config.train.get('gate_init', 0.1)))
    return EMAJEPA(encoder=encoder, predictor=predictor, ema_decay=float(config.train.get('ema_decay', 0.996)))

def build_jepa(config):
    predictor_name = str(config.model.get('predictor', 'conv')).lower()
    target_encoder = str(config.model.get('target_encoder', 'shared')).lower()
    if target_encoder == 'ema':
        if predictor_name != 'gated_residual':
            raise ValueError('EMA target encoder requires model.predictor=gated_residual')
        return build_ema_slow_svreg_jepa(config)
    if target_encoder != 'shared':
        raise ValueError(f'Unknown model.target_encoder={target_encoder!r}; choose shared or ema')
    if predictor_name == 'conv':
        return build_baseline_jepa(config)
    if predictor_name == 'gated_residual':
        return build_slow_svreg_jepa(config)
    raise ValueError(f'Unknown model.predictor={predictor_name!r}; choose conv or gated_residual')
