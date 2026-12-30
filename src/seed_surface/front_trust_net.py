"""Predict local errors along a short surface rollout."""
from torch import nn


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(width), nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
        )

    def forward(self, x):
        return x + self.layers(x)


class Trust(nn.Module):
    """Return good vertex, distant vertex and good face logits and a normal offset."""

    def __init__(self, width=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm2d(77),
            nn.Conv2d(77, width, 1, bias=False),
            *(Block(width, d) for d in (1, (1, 2), 2, (1, 4), 1)),
            nn.BatchNorm2d(width), nn.SiLU(), nn.Conv2d(width, 4, 1),
        )

    def forward(self, signals):
        return self.net(signals.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
