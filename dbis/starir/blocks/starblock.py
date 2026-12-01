"""StarBlock of StarIR: norm -> StarModule (8x8 patch FFT filter, star product with a gated depthwise branch, channel
unit) and norm -> DFFN (gated depthwise FFN followed by an 8x8 patch FFT filter). fast=True (dbisf): the same block
through blocks/fast.py (patch filters as 64 x 64 matrices, folded norms, float16 weights)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fast as FB
from .norm import LayerNorm
from .pool import AvgPool2d

PATCH = 8


def patch_fft_filter(x, filt):
    """x [B, C, H, W] (H, W multiples of 8): rfft2 over 8x8 patches, times filt [C, 1, 1, 8, 5], back (float32)."""
    b, c, h, w = x.shape
    xp = x.float().reshape(b, c, h // PATCH, PATCH, w // PATCH, PATCH).permute(0, 1, 2, 4, 3, 5)
    y = torch.fft.irfft2(torch.fft.rfft2(xp) * filt, s=(PATCH, PATCH))
    return y.permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)


class DFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.fft = nn.Parameter(torch.ones((dim, 1, 1, PATCH, PATCH // 2 + 1)))
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return patch_fft_filter(self.project_out(F.gelu(x1) * x2), self.fft)


class SpatialOperation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(dim, dim, 3, 1, 1, groups=dim), nn.Sigmoid())

    def forward(self, x):
        return x * self.block(x)


class StarModule(nn.Module):
    def __init__(self, dim, bias, basesize=None):
        super().__init__()
        self.dim = dim
        self.to_hidden = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 2, dim * 2, 3, 1, 1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        self.norm = LayerNorm(dim, "WithBias")
        self.fft_FSAS = nn.Parameter(torch.ones((dim, 1, 1, PATCH, PATCH // 2 + 1)))
        self.spatial = SpatialOperation(dim)
        gap = AvgPool2d(basesize) if basesize else nn.AdaptiveAvgPool2d((1, 1))
        self.plain_channel = nn.Sequential(gap, nn.Conv2d(dim, dim, 1, bias=bias))

    def forward(self, x):
        q, v = self.to_hidden_dw(self.to_hidden(x)).split([self.dim, self.dim], dim=1)
        out = self.norm(patch_fft_filter(q, self.fft_FSAS))
        out = self.spatial(v) * out
        out = self.plain_channel(out) * out
        return self.project_out(out)


class StarBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=3, bias=False, LayerNorm_type="WithBias", basesize=None, fast=False,
                 cells=False):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = StarModule(dim, bias, basesize)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = DFFN(dim, ffn_expansion_factor, bias)
        self.basesize, self.fast, self.cells = basesize, fast, cells

    def prepare_fast(self):
        FB.prepare(self)

    def forward(self, x):
        if self.fast:
            return FB.forward(self, x, self.basesize, self.cells)
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
