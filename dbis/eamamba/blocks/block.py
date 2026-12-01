"""MambaFormerBlock of EAMamba (models/eamamba.py): LayerNorm -> ExtendedMamba -> residual, LayerNorm -> channel mixer
(SimpleFFN in the released checkpoints, GDFN also ported) -> residual; plus the resizing convs."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import ExtendedMamba


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class LayerNorm(nn.Module):
    """Channel LayerNorm on [B, C, H, W] (through b (h w) c, as the authors)."""

    def __init__(self, dim, layernorm_type="WithBias"):
        super().__init__()
        self.body = BiasFree_LayerNorm(dim) if layernorm_type == "BiasFree" else WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        return self.body(x.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)


class SimpleFFN(nn.Module):
    def __init__(self, dim, bias, ffn_expansion_factor=2):
        super().__init__()
        ch = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, ch, 1, bias=bias)
        self.project_out = nn.Conv2d(ch // 2, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.project_in(x).chunk(2, dim=1)
        return self.project_out(x1 * x2)


class GDFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hf = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hf * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hf * 2, hf * 2, 3, padding=1, groups=hf * 2, bias=bias)
        self.project_out = nn.Conv2d(hf, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class MambaFormerBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, layernorm_type, scan_transform, mamba_cfg,
                 channel_mixer_type="simple"):
        super().__init__()
        self.norm1 = LayerNorm(dim, layernorm_type)
        self.mamba = ExtendedMamba(dim, scan_transform, **mamba_cfg)
        self.norm2 = LayerNorm(dim, layernorm_type)
        if channel_mixer_type == "simple":
            self.ffn = SimpleFFN(dim, bias, ffn_expansion_factor)
        elif channel_mixer_type == "gdfn":
            self.ffn = GDFN(dim, ffn_expansion_factor, bias)
        else:
            raise NotImplementedError(channel_mixer_type)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.mamba(self.norm1(x).view(b, c, -1).transpose(1, 2), (h, w))
        x = x + y.permute(0, 2, 1).reshape(b, c, h, w)
        return x + self.ffn(self.norm2(x))


def create_blocks(n, dim, **kw):
    return nn.Sequential(*[MambaFormerBlock(dim, **kw) for _ in range(n)])


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, padding=1, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)
