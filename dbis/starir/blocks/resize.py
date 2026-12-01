"""Patch embedding, bilinear down / up sampling with a 3x3 conv, and the 1x1 skip fusion of StarIR."""
import torch
import torch.nn as nn


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, 1, 1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False),
                                  nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                  nn.Conv2d(n_feat, n_feat // 2, 3, 1, 1, bias=False))

    def forward(self, x):
        return self.body(x)


class Fuse(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.conv = nn.Conv2d(n_feat * 2, n_feat, 1, 1, 0)

    def forward(self, enc, dnc):
        return self.conv(torch.cat((enc, dnc), dim=1))
