"""3D-MaxViT-Tiny hybrid attention baseline for brain-age estimation.

Adapted to 3D structural MRI volumes (91 x 109 x 91) from the MaxViT hybrid
attention architecture evaluated for Alzheimer's disease MRI classification by
Demirtas Alpsalaz et al. (2025), as benchmarked in Section 2.6 and Table 2.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SqueezeExcite3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class _MBConv3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand: int = 4):
        super().__init__()
        mid = in_ch * expand
        self.use_res = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.BatchNorm3d(in_ch),
            nn.Conv3d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm3d(mid),
            nn.GELU(),
            nn.Conv3d(
                mid, mid, kernel_size=3, stride=stride, padding=1, groups=mid, bias=False
            ),
            nn.BatchNorm3d(mid),
            nn.GELU(),
            _SqueezeExcite3D(mid),
            nn.Conv3d(mid, out_ch, kernel_size=1, bias=False),
        )
        self.proj = (
            nn.Sequential(
                nn.AvgPool3d(kernel_size=stride, stride=stride, ceil_mode=True)
                if stride > 1
                else nn.Identity(),
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            )
            if not self.use_res
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_res:
            return x + self.block(x)
        return self.proj(x) + self.block(x)


class _MultiAxisAttention3D(nn.Module):
    """3D Window/Block or Grid multi-head self-attention with FFN residual."""

    def __init__(self, dim: int, num_heads: int = 4, window_size: int = 4, grid: bool = False):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.grid = grid
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        ws = self.window_size
        pd = (ws - d % ws) % ws
        ph = (ws - h % ws) % ws
        pw = (ws - w % ws) % ws
        xp = F.pad(x, (0, pw, 0, ph, 0, pd)) if (pd or ph or pw) else x
        _, _, dp, hp, wp = xp.shape
        gd, gh, gw = dp // ws, hp // ws, wp // ws

        if not self.grid:
            # Block attention: group local ws^3 windows
            tok = (
                xp.view(b, c, gd, ws, gh, ws, gw, ws)
                .permute(0, 2, 4, 6, 3, 5, 7, 1)
                .reshape(b * gd * gh * gw, ws * ws * ws, c)
            )
        else:
            # Grid attention: sparse global stride-ws windows
            tok = (
                xp.view(b, c, gd, ws, gh, ws, gw, ws)
                .permute(0, 3, 5, 7, 2, 4, 6, 1)
                .reshape(b * ws * ws * ws, gd * gh * gw, c)
            )

        t_norm = self.norm1(tok)
        attn_out, _ = self.attn(t_norm, t_norm, t_norm, need_weights=False)
        tok = tok + attn_out
        tok = tok + self.mlp(self.norm2(tok))

        if not self.grid:
            out = (
                tok.view(b, gd, gh, gw, ws, ws, ws, c)
                .permute(0, 7, 1, 4, 2, 5, 3, 6)
                .reshape(b, c, dp, hp, wp)
            )
        else:
            out = (
                tok.view(b, ws, ws, ws, gd, gh, gw, c)
                .permute(0, 7, 4, 1, 5, 2, 6, 3)
                .reshape(b, c, dp, hp, wp)
            )
        return out[:, :, :d, :h, :w]


class _MaxViTBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, num_heads: int = 4, window_size: int = 4):
        super().__init__()
        self.mbconv = _MBConv3D(in_ch, out_ch, stride=stride)
        self.block_attn = _MultiAxisAttention3D(
            out_ch, num_heads=num_heads, window_size=window_size, grid=False
        )
        self.grid_attn = _MultiAxisAttention3D(
            out_ch, num_heads=num_heads, window_size=window_size, grid=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mbconv(x)
        x = self.block_attn(x)
        x = self.grid_attn(x)
        return x


class MaxViT3DTiny(nn.Module):
    """3D-MaxViT-Tiny hybrid attention baseline for volumetric brain-age regression."""

    def __init__(
        self,
        in_ch: int = 1,
        dims: Tuple[int, int, int, int] = (64, 128, 256, 512),
        depths: Tuple[int, int, int, int] = (2, 2, 4, 2),
        window_size: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_ch, dims[0], kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(dims[0]),
            nn.GELU(),
            nn.Conv3d(dims[0], dims[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm3d(dims[0]),
            nn.GELU(),
        )

        stages = []
        prev_ch = dims[0]
        for stage_idx, (dim, depth) in enumerate(zip(dims, depths)):
            heads = max(dim // 32, 2)
            blocks = []
            for blk_idx in range(depth):
                stride = 2 if (blk_idx == 0 and stage_idx > 0) else 1
                blocks.append(
                    _MaxViTBlock3D(
                        prev_ch if blk_idx == 0 else dim,
                        dim,
                        stride=stride,
                        num_heads=heads,
                        window_size=window_size,
                    )
                )
            stages.append(nn.Sequential(*blocks))
            prev_ch = dim
        self.stages = nn.ModuleList(stages)

        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dims[-1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        pooled = x.mean(dim=(2, 3, 4))
        return self.head(self.norm(pooled))
