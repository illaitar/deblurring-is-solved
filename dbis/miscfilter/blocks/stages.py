"""Stage modules of MISCFilter (models/MISCFilterNet.py): EBlock / DBlock (ResBlock stacks), AFF, SCM, FAM, flow_warp."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import BasicConv
from .fft_resblock import ResBlock


class EBlock(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.layers = nn.Sequential(*[ResBlock(c) for _ in range(n)])

    def forward(self, x):
        return self.layers(x)


DBlock = EBlock


class AFF(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(BasicConv(cin, cout, 1, relu=True), BasicConv(cout, cout, 3, relu=False))

    def forward(self, x1, x2, x4):
        return self.conv(torch.cat([x1, x2, x4], 1))


class SCM(nn.Module):
    def __init__(self, c, cin=3):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(cin, c // 4, 3, relu=True), BasicConv(c // 4, c // 2, 1, relu=True),
            BasicConv(c // 2, c // 2, 3, relu=True), BasicConv(c // 2, c - cin, 1, relu=True))
        self.conv = BasicConv(c, c, 1, relu=False)

    def forward(self, x):
        return self.conv(torch.cat([x, self.main(x)], 1))


class FAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.merge = BasicConv(c, c, 3, relu=False)

    def forward(self, x1, x2):
        return x1 + self.merge(x1 * x2)


def flow_warp(x, flow):
    """flow (B, H, W, 2) in pixels; bilinear, zero padding, align_corners=True (the authors' flow_warp)."""
    _, _, h, w = x.shape
    gy, gx = torch.meshgrid(torch.arange(0, h, device=x.device, dtype=x.dtype),
                            torch.arange(0, w, device=x.device, dtype=x.dtype), indexing="ij")
    g = torch.stack((gx, gy), 2) + flow
    g = torch.stack((2.0 * g[..., 0] / max(w - 1, 1) - 1.0, 2.0 * g[..., 1] / max(h - 1, 1) - 1.0), 3).to(x.dtype)
    return F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=True)
