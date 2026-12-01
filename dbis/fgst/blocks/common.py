"""Convolutional parts shared by FGST (mmedit sr_backbone_utils / basicvsr_net / flow_warp of VR-Baseline)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlockNoBN(nn.Module):
    """conv - ReLU - conv + identity (mmedit ResidualBlockNoBN, res_scale 1)."""

    def __init__(self, mid_channels=64, res_scale=1.0):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv2(self.relu(self.conv1(x)))
        return identity + out * self.res_scale


def make_layer(block, num_blocks, **kwarg):
    return nn.Sequential(*[block(**kwarg) for _ in range(num_blocks)])


class ResidualBlocksWithInputConv(nn.Module):
    """conv + LeakyReLU(0.1) + num_blocks ResidualBlockNoBN (basicvsr_net)."""

    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),
                                  make_layer(ResidualBlockNoBN, num_blocks, mid_channels=out_channels))

    def forward(self, feat):
        return self.main(feat)


def _grid(h, w, like):
    gy, gx = torch.meshgrid(torch.arange(0, h, device=like.device), torch.arange(0, w, device=like.device),
                            indexing="ij")
    return torch.stack((gx, gy), 2).type_as(like)


def flow_warp(x, flow, interpolation="bilinear", padding_mode="zeros", align_corners=True):
    """x (n, c, h, w) warped by flow (n, h, w, 2) in pixels (mmedit flow_warp)."""
    _, _, h, w = x.size()
    grid_flow = _grid(h, w, x) + flow
    gx = 2.0 * grid_flow[:, :, :, 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * grid_flow[:, :, :, 1] / max(h - 1, 1) - 1.0
    return F.grid_sample(x, torch.stack((gx, gy), dim=3), mode=interpolation, padding_mode=padding_mode,
                         align_corners=align_corners)
