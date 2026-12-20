import torch
from src.encoders import ConvEncoder
from src.models import JEPA
from src.predictors import ConvPredictor

def test_jepa_preserves_prediction_target_shape():
    encoder = ConvEncoder(in_channels=11, dims=[4, 8, 16, 32, 32], num_res_blocks=[1, 1, 1, 1, 1], num_frames=4)
    model = JEPA(encoder, ConvPredictor(channels=encoder.output_dim))
    context = torch.randn(2, 11, 4, 32, 32)
    target = torch.randn_like(context)
    outputs = model(context, target)
    assert outputs['context_embedding'].shape == (2, 32, 2, 2)
    assert outputs['prediction'].shape == outputs['target_embedding'].shape

def test_course_encoder_parameter_budget():
    encoder = ConvEncoder(in_channels=11, dims=[16, 32, 64, 128, 128], num_res_blocks=[3, 3, 3, 9, 3], num_frames=4)
    assert sum((parameter.numel() for parameter in encoder.parameters())) < 100000000
