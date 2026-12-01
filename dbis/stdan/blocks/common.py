"""Residual block and flow warping of STDAN (models/model/blocks.py, models/submodules.py, utils/network_utils.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """conv - ReLU - conv + x (models/model/blocks.ResBlock, same channels, stride 1)."""

    def __init__(self, ch, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size, 1, kernel_size // 2)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size, 1, kernel_size // 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) + x


def conv_lrelu(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1), nn.LeakyReLU(0.1, inplace=True))


def _grid(x, flo):
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    vgrid = torch.stack((xx, yy), 0).float()[None] + flo
    gx = 2.0 * vgrid[:, 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * vgrid[:, 1] / max(h - 1, 1) - 1.0
    return torch.stack((gx, gy), -1)


def warp(x, flo):
    """models/submodules.warp: bilinear, border padding, align_corners=True."""
    return F.grid_sample(x, _grid(x, flo), padding_mode="border", align_corners=True)


def warp_masked(x, flo):
    """utils/network_utils.warp (used in the flow composition of MMA): border sampling, then zero where a sample of
    ones (zeros padding) falls below 0.999."""
    g = _grid(x, flo)
    out = F.grid_sample(x, g, padding_mode="border", align_corners=True)
    mask = F.grid_sample(torch.ones_like(x), g, align_corners=True)
    mask = torch.where(mask < 0.999, torch.zeros_like(mask), mask)
    mask = torch.where(mask > 0, torch.ones_like(mask), mask)
    return out * mask
