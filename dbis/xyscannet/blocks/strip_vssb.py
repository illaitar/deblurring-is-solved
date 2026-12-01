"""Strip_VSSB (models/XYScanNetP.py): two GDFN feed-forward halves, with Intra_VSSM / Inter_VSSM before them in the
decoder (ssm=True); the Restormer-style LayerNorm over channels; patch embedding and the bilinear resize convs."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vssm import Inter_VSSM, Intra_VSSM


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    """Over channels of [B, C, H, W] (the authors' to_3d -> norm -> to_4d)."""

    def __init__(self, dim):
        super().__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(b, c, h, w)


class GDFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.silu(x1) * x2)


class Strip_VSSB(nn.Module):
    def __init__(self, dim, vssm_expansion_factor=1, ffn_expansion_factor=1, bias=False, ssm=False):
        super().__init__()
        self.ssm = ssm
        if ssm:
            self.norm1_ssm = LayerNorm(dim)
            self.norm2_ssm = LayerNorm(dim)
            self.intra = Intra_VSSM(dim, vssm_expansion_factor, bias)
            self.inter = Inter_VSSM(dim, vssm_expansion_factor, bias)
        self.norm1_ffn = LayerNorm(dim)
        self.norm2_ffn = LayerNorm(dim)
        self.ffn1 = GDFN(dim, ffn_expansion_factor, bias)
        self.ffn2 = GDFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        if self.ssm:
            x = x + self.intra(self.norm1_ssm(x))
        x = x + self.ffn1(self.norm1_ffn(x))
        if self.ssm:
            x = x + self.inter(self.norm2_ssm(x))
        return x + self.ffn2(self.norm2_ffn(x))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=144, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False),
                                  nn.Conv2d(n_feat, n_feat * 2, 3, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                  nn.Conv2d(n_feat, n_feat // 2, 3, padding=1, bias=False))

    def forward(self, x):
        return self.body(x)
