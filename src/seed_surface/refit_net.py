"""Estimate signed depth from a normal section of the original CT."""

import torch
from torch import nn


class ProfileBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return x + self.conv(x)


class SurfaceNet(nn.Module):
    """Reduce a 9 × 9 patch to a depth profile, preserving one native voxel per bin."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = (1, 24, 40, 64, 96)
        for a, b in zip(channels, channels[1:]):
            layers.extend((
                nn.Conv3d(a, b, 3, padding=(1, 0, 0), bias=False),
                nn.BatchNorm3d(b),
                nn.SiLU(),
            ))
        self.stem = nn.Sequential(*layers)
        self.body = nn.Sequential(*(ProfileBlock(96, d) for d in (1, 2, 4, 8, 4, 2, 1)))
        self.output = nn.Sequential(nn.BatchNorm1d(96), nn.SiLU(), nn.Conv1d(96, 1, 1))

    def forward(self, ct):
        """Return 25 logits, ordered from −12 to +12 along the supplied normal."""
        if ct.ndim != 4 or ct.shape[1:] != (41, 9, 9):
            raise ValueError("Expected CT windows with shape (batch, 41, 9, 9)")
        x = ct.float().flatten(1)
        x = x - x.mean(1, keepdim=True)
        x = x * torch.rsqrt((x*x).mean(1, keepdim=True) + 16.)
        features = self.stem(x.view(-1, 1, 41, 9, 9))
        return self.output(self.body(features[:, :, :, 0, 0].contiguous()))[:, 0, 8:33].float()
