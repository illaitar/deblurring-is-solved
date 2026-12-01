"""Resizing and fusion modules of BioIR: bilinear Downsample / Upsample + 3x3 conv, the 1x1 Fuse of the skips."""
import torch
import torch.nn as nn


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


class Fuse(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.conv = nn.Conv2d(n_feat * 2, n_feat, 1)

    def forward(self, enc, dnc):
        return self.conv(torch.cat((enc, dnc), dim=1))
