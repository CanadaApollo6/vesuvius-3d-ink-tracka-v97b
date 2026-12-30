"""Inference-only depth stem and 2D residual U-Net for the four public readers.

State names follow Villa's Local3DStem2DUNet and NetworkFromConfig. Only the
ink head and the five upsampling levels are present in these checkpoints.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from torch import nn

from . import ink_weights, reader

WEIGHTS = {
    "v3": ("reader-v3.pth", reader.WEIGHTS["v3"]),
    "v4": ("reader-v4.pth", reader.WEIGHTS["v4"]),
    **{f"ink{i}": (ink_weights.seed_source(i).name, sha)
       for i, (_, sha) in ink_weights.SEEDS.items()},
}


class Fusion(nn.Module):
    """Attend along depth and keep a separate maximum for each channel."""

    def __init__(self):
        super().__init__()
        layers = []
        for n in (1, 16):
            layers.extend([
                nn.Conv3d(n, 16, 3, padding=1, bias=False),
                nn.InstanceNorm3d(16, affine=True),
                nn.LeakyReLU(inplace=True),
            ])
        self.features = nn.Sequential(*layers)
        self.attention_logits = nn.Conv3d(16, 1, 1)

    def forward(self, x):
        feat = self.features(x)
        weights = self.attention_logits(feat).float().softmax(dim=2).to(feat.dtype)
        return torch.cat(((feat * weights).sum(2), feat.amax(2)), 1)


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth_fusion = Fusion()
        self.network = nn.Module()
        c = (32, 64, 128, 256, 320, 320)
        ops = dict(
            conv_op=nn.Conv2d, conv_bias=True, norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True, "negative_slope": 0.01},
        )
        self.network.shared_encoder = ResidualEncoder(
            input_channels=32, n_stages=len(c), features_per_stage=c, kernel_sizes=3,
            strides=[1, 2, 2, 2, 2, 2], n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
            return_skips=True, **ops,
        )
        decoder = self.network.shared_decoder = nn.Module()
        decoder.transpconvs = nn.ModuleList()
        decoder.stages = nn.ModuleList()
        for i in range(len(c) - 1, 0, -1):
            k = c[i - 1]
            decoder.transpconvs.append(nn.ConvTranspose2d(c[i], k, 2, stride=2))
            decoder.stages.append(StackedConvBlocks(
                num_convs=1, input_channels=2 * k, output_channels=k,
                kernel_size=3, initial_stride=1, **ops,
            ))
        self.network.task_heads = nn.ModuleDict({"ink": nn.Conv2d(32, 1, 1)})

    def forward(self, x):
        if x.ndim != 5 or x.shape[1:3] != (1, 17):
            raise ValueError("Expected one channel and 17 depth samples")
        skips = self.network.shared_encoder(self.depth_fusion(x))
        y = skips[-1]
        dec = self.network.shared_decoder
        for up, conv, skip in zip(dec.transpconvs, dec.stages, skips[-2::-1], strict=True):
            y = conv(torch.cat((up(y), skip), 1))
        return self.network.task_heads["ink"](y)


def verify(folder, keys):
    if not keys or any(k not in WEIGHTS for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("Specify distinct public reader keys")
    result = {}
    for k in keys:
        name, sha = WEIGHTS[k]
        with (Path(folder) / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected digest for {name}")
        result[k] = sha
    return result


def load(folder, keys, *, device):
    models = []
    for k in verify(folder, keys):
        path = Path(folder) / WEIGHTS[k][0]
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        net = Reader()
        net.load_state_dict(state, strict=True)
        del state
        models.append(net.to(device).eval())
    return models


def normalized(stacks):
    if stacks.dtype != torch.uint8 or stacks.ndim != 4 or stacks.shape[1] != 17:
        raise ValueError("Expected byte N×17×H×W stacks")
    lut = reader.tables(stacks.cpu().contiguous().numpy())
    ix = torch.arange(len(stacks), device=stacks.device)[:, None, None, None]
    return torch.as_tensor(lut, device=stacks.device)[ix, stacks.int()][:, None]


@torch.inference_mode()
def probabilities(nets, stacks, *, batch=2, rotate=False):
    """Return one probability image per stack. All statistics stay within a stack."""
    out = []
    for piece in stacks.split(batch):
        x = normalized(piece)
        if x.is_cuda:
            x = x.half().contiguous(memory_format=torch.channels_last_3d)
        scores = []
        for net in nets:
            for flip in range(2 if rotate else 1):
                y = net(x.flip((-2, -1)) if flip else x).float().sigmoid()[:, 0]
                scores.append(y.flip((-2, -1)) if flip else y)
        out.append(torch.stack(scores).mean(0).cpu().numpy())
    prob = np.concatenate(out)
    if not np.isfinite(prob).all():
        raise ValueError("Nonfinite ink prediction")
    return prob
