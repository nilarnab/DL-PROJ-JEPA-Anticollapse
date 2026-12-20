from __future__ import annotations
from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F

class ChannelLayerNorm(nn.Module):

    def __init__(self, channels, eps=1e-06, channels_first=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps
        self.channels_first = channels_first
        self.normalized_shape = (channels,)

    def forward(self, inputs):
        if not self.channels_first:
            return F.layer_norm(inputs, self.normalized_shape, self.weight, self.bias, self.eps)
        mean = inputs.mean(dim=1, keepdim=True)
        variance = (inputs - mean).square().mean(dim=1, keepdim=True)
        outputs = (inputs - mean) / torch.sqrt(variance + self.eps)
        broadcast_shape = (self.weight.shape[0],) + (1,) * (inputs.ndim - 2)
        return self.weight.view(broadcast_shape) * outputs + self.bias.view(broadcast_shape)

class ResidualBlock(nn.Module):

    def __init__(self, channels, spatial_dims, layer_scale=1e-06):
        super().__init__()
        if spatial_dims not in (2, 3):
            raise ValueError(f'spatial_dims must be 2 or 3, got {spatial_dims}')
        convolution = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.spatial_dims = spatial_dims
        self.depthwise = convolution(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = ChannelLayerNorm(channels, channels_first=False)
        self.expand = nn.Linear(channels, 4 * channels)
        self.activation = nn.GELU()
        self.project = nn.Linear(4 * channels, channels)
        self.scale = nn.Parameter(layer_scale * torch.ones(channels))

    def forward(self, inputs):
        residual = inputs
        outputs = self.depthwise(inputs)
        if self.spatial_dims == 3:
            outputs = outputs.permute(0, 2, 3, 4, 1)
            channel_first_order = (0, 4, 1, 2, 3)
        else:
            outputs = outputs.permute(0, 2, 3, 1)
            channel_first_order = (0, 3, 1, 2)
        outputs = self.norm(outputs)
        outputs = self.project(self.activation(self.expand(outputs)))
        outputs = outputs * self.scale
        outputs = outputs.permute(*channel_first_order)
        return residual + outputs

class ConvEncoder(nn.Module):

    def __init__(self, in_channels, dims, num_res_blocks, num_frames):
        super().__init__()
        if num_frames not in (4, 16):
            raise ValueError(f'The baseline supports 4 or 16 frames, got {num_frames}')
        if len(dims) != len(num_res_blocks):
            raise ValueError('dims and num_res_blocks must have the same length')
        if num_frames == 16 and len(dims) != 5:
            raise ValueError('The 16-frame baseline requires five encoder stages')
        if num_frames == 4 and len(dims) < 4:
            raise ValueError('The 4-frame baseline requires at least four encoder stages')
        self.dims = tuple((int(value) for value in dims))
        self.num_frames = int(num_frames)
        self.downsample_layers = nn.ModuleList()
        self.residual_stages = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(nn.Conv3d(in_channels, self.dims[0], kernel_size=(1, 4, 4), padding='same'), ChannelLayerNorm(self.dims[0])))
        if num_frames == 16:
            stage_spatial_dims = [3, 3, 3, 3, 2]
            for stage in range(len(self.dims) - 1):
                self.downsample_layers.append(nn.Sequential(ChannelLayerNorm(self.dims[stage]), nn.Conv3d(self.dims[stage], self.dims[stage + 1], kernel_size=2, stride=2)))
        else:
            stage_spatial_dims = [3, 3, 3] + [2] * (len(self.dims) - 3)
            for stage in range(3):
                temporal_downsample = stage % 2 == 0
                kernel = 2 if temporal_downsample else (1, 2, 2)
                stride = 2 if temporal_downsample else (1, 2, 2)
                self.downsample_layers.append(nn.Sequential(ChannelLayerNorm(self.dims[stage]), nn.Conv3d(self.dims[stage], self.dims[stage + 1], kernel_size=kernel, stride=stride)))
            for stage in range(3, len(self.dims) - 1):
                self.downsample_layers.append(nn.Sequential(ChannelLayerNorm(self.dims[stage]), nn.Conv2d(self.dims[stage], self.dims[stage + 1], kernel_size=2, stride=2)))
        for channels, blocks, spatial_dims in zip(self.dims, num_res_blocks, stage_spatial_dims, strict=True):
            self.residual_stages.append(nn.Sequential(*[ResidualBlock(channels, spatial_dims=spatial_dims) for _ in range(int(blocks))]))

    @property
    def output_dim(self):
        return self.dims[-1]

    def forward(self, inputs):
        if inputs.ndim != 5:
            raise ValueError(f'ConvEncoder expects (batch, channels, time, height, width), got {tuple(inputs.shape)}')
        outputs = inputs
        for downsample, residual_stage in zip(self.downsample_layers, self.residual_stages, strict=True):
            outputs = downsample(outputs)
            if outputs.ndim == 5 and outputs.shape[2] == 1:
                outputs = outputs.squeeze(2)
            outputs = residual_stage(outputs)
        return outputs
