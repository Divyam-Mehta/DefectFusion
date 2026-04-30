from __future__ import annotations

import torch
from torch import nn


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BranchEncoder(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 24):
        super().__init__()
        self.features = nn.Sequential(
            DownBlock(in_channels, base_channels),
            DownBlock(base_channels, base_channels * 2),
            DownBlock(base_channels * 2, base_channels * 4),
            DownBlock(base_channels * 4, base_channels * 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class FusionBottleneck(nn.Module):
    def __init__(self, in_channels: int, bottleneck_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
        )
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(bottleneck_channels, bottleneck_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels // 2, bottleneck_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        a = self.attn(z)
        return z * a


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DefectFusionAutoencoder(nn.Module):
    def __init__(self, base_channels: int = 24):
        super().__init__()
        self.rgb_encoder = BranchEncoder(3, base_channels=base_channels)
        self.edge_encoder = BranchEncoder(1, base_channels=base_channels)
        self.texture_encoder = BranchEncoder(1, base_channels=base_channels)

        enc_channels = base_channels * 4
        self.fusion = FusionBottleneck(enc_channels * 3, bottleneck_channels=enc_channels * 2)

        self.decoder = nn.Sequential(
            UpBlock(enc_channels * 2, base_channels * 4),
            UpBlock(base_channels * 4, base_channels * 2),
            UpBlock(base_channels * 2, base_channels),
            UpBlock(base_channels, base_channels),
            nn.Conv2d(base_channels, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, rgb: torch.Tensor, edge: torch.Tensor, texture: torch.Tensor) -> torch.Tensor:
        rgb_feat = self.rgb_encoder(rgb)
        edge_feat = self.edge_encoder(edge)
        texture_feat = self.texture_encoder(texture)
        fused = torch.cat([rgb_feat, edge_feat, texture_feat], dim=1)
        z = self.fusion(fused)
        recon = self.decoder(z)
        return recon


def build_model(base_channels: int = 24) -> DefectFusionAutoencoder:
    return DefectFusionAutoencoder(base_channels=base_channels)
