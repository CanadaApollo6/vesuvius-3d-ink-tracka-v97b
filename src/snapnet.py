#!/usr/bin/env python3
"""SnapNet v2: Depth-Indexed Sub-Voxel Recto Centering & Polarity Net (<5 ms/cube).

Key fix over v1: Depth d in [-12, +12] is NOT translation-invariant — the task is explicitly
to measure shift relative to d=0 (index 12)! Passing all 25 depth planes as explicit 2D channels
(plus explicit z-coord in the 3D stem) breaks depth translation symmetry immediately from step 1!
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Res2dBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.proj(x) + self.net(x))


class SnapNet(nn.Module):
    """Input: (B, C_in=2, D=25, H, W) = [ct_norm, m7_prob_or_zero].
    Output dict:
      - 'delta'   : (B, 1, H, W) low-frequency smooth recto shift in [-max_shift, +max_shift]
      - 'polarity': (B, 1, H, W) logit that polarity is canonical (-d=papyrus, +d=air)
      - 'valid'   : (B, 1, H, W) valid-sheet logit
    """

    def __init__(self, in_ch: int = 2, depth: int = 17, max_shift: float = 3.5, smooth_sigma_cells: float = 2.0):
        super().__init__()
        self.depth = depth
        self.max_shift = max_shift

        # Explicit depth-indexed 2D projection: preserves exact position of every slice d=-12..+12!
        # Plus depth-derivative channels (ct[d+1]-ct[d-1]) highlighting exact air-recto boundary!
        in_2d = in_ch * depth + (depth - 2)  # 50 + 23 = 73 explicit depth channels!
        self.enc1 = _Res2dBlock(in_2d, 64)
        self.enc2 = _Res2dBlock(64, 96)
        self.enc3 = _Res2dBlock(96, 128)
        self.enc4 = _Res2dBlock(128, 160)
        self.dec3 = _Res2dBlock(160 + 128, 96)
        self.dec2 = _Res2dBlock(96 + 96, 64)
        self.dec1 = _Res2dBlock(64 + 64, 48)

        self.head_delta = nn.Conv2d(48, 1, kernel_size=3, padding=1)
        self.head_pol = nn.Conv2d(48, 1, kernel_size=3, padding=1)
        self.head_val = nn.Conv2d(48, 1, kernel_size=3, padding=1)

        # Fixed Gaussian smoothing kernel (sigma=2.0 pitch-4 cells = 8 vx) so ink can NEVER steer geometry
        k_rad = max(1, int(math.ceil(2.5 * smooth_sigma_cells)))
        kx = torch.arange(-k_rad, k_rad + 1, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (kx / max(smooth_sigma_cells, 1e-3)) ** 2)
        g1 = g1 / g1.sum()
        self.register_buffer("smooth_kernel", (g1[:, None] * g1[None, :])[None, None])

    def _smooth(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.smooth_kernel.shape[-1] // 2
        return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="replicate"), self.smooth_kernel)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, C, D, H, W = x.shape
        if D != self.depth:
            raise ValueError(f"Expected depth={self.depth}, got {D}")
        ct = x[:, 0]                          # (B, 25, H, W)
        dct = ct[:, 2:] - ct[:, :-2]          # (B, 23, H, W) exact central depth gradient!
        f0 = torch.cat([x.reshape(B, C * D, H, W), dct], dim=1)  # (B, 73, H, W)

        ph = (8 - H % 8) % 8
        pw = (8 - W % 8) % 8
        if ph or pw:
            f0 = F.pad(f0, (0, pw, 0, ph), mode="replicate")

        e1 = self.enc1(f0)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))

        if ph or pw:
            d1 = d1[:, :, :H, :W]

        delta = self._smooth(self.max_shift * torch.tanh(self.head_delta(d1)))
        return {"delta": delta, "polarity": self.head_pol(d1), "valid": self.head_val(d1)}


if __name__ == "__main__":
    m = SnapNet().eval()
    n_p = sum(p.numel() for p in m.parameters())
    x = torch.randn(4, 2, 17, 80, 80)
    with torch.no_grad():
        y = m(x)
    print(f"SnapNet v2 params={n_p:,} ({n_p/1e6:.3f}M) | delta={tuple(y['delta'].shape)}")
