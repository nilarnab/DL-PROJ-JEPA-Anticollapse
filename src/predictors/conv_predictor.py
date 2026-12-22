from torch import nn
from src.encoders.conv_encoder import ResidualBlock

class ConvPredictor(nn.Module):

    def __init__(self, channels, expansion=2):
        super().__init__()
        hidden_channels = channels * expansion
        self.network = nn.Sequential(nn.Conv2d(channels, hidden_channels, kernel_size=2, padding=1), ResidualBlock(hidden_channels, spatial_dims=2), nn.Conv2d(hidden_channels, channels, kernel_size=2))

    def forward(self, embedding):
        if embedding.ndim != 4:
            raise ValueError(f'ConvPredictor expects (batch, channels, height, width), got {tuple(embedding.shape)}')
        return self.network(embedding)
