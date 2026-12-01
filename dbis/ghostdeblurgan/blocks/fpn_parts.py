"""The FPN parts of Ghost-DeblurGAN (models/fpn_ghostnet.py): the half-instance norm (HINet), the norm-free GhostModule
that replaces the plain convolutions, the FPN head."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HINet(nn.Module):
    """InstanceNorm (affine) on the first ceil(C/2) channels, the rest passed through."""

    def __init__(self, in_ch):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(in_ch - in_ch // 2, affine=True)

    def forward(self, x):
        ci = x.shape[1] - x.shape[1] // 2
        return torch.cat([self.instance_norm(x[:, :ci]), x[:, ci:]], dim=1)


class GhostModule(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, bias=False):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = nn.Sequential(nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=bias))
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=bias))

    def forward(self, x):
        x1 = self.primary_conv(x)
        return torch.cat([x1, self.cheap_operation(x1)], dim=1)[:, :self.oup]


class FPNHead(nn.Module):
    def __init__(self, num_in, num_mid, num_out):
        super().__init__()
        self.block0 = GhostModule(num_in, num_mid, kernel_size=3)
        self.block1 = GhostModule(num_mid, num_out, kernel_size=3)

    def forward(self, x):
        return F.relu(self.block1(F.relu(self.block0(x))))


def ghost_norm_relu(cin, cout):
    """GhostModule(3x3, bias) -> HINet -> ReLU (td1-3, smooth, smooth2)."""
    return nn.Sequential(GhostModule(cin, cout, kernel_size=3, bias=True), HINet(cout), nn.ReLU(inplace=True))
