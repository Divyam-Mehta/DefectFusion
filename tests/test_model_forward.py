import torch

from src.ad_model import build_model


def test_forward_pass():
    model = build_model(base_channels=8)
    rgb = torch.rand(2, 3, 256, 256)
    edge = torch.rand(2, 1, 256, 256)
    texture = torch.rand(2, 1, 256, 256)
    out = model(rgb, edge, texture)
    assert out.shape == (2, 3, 256, 256)
