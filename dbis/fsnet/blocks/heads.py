"""SCM (shallow features of the downscaled input) and FAM (merge with the encoder features), as in the authors' FSNet.py."""
import torch
import torch.nn as nn

from .layers import BasicConv


class SCM(nn.Module):
    def __init__(self, out_plane):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(3, out_plane // 4, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane, kernel_size=1, stride=1, relu=False),
            nn.InstanceNorm2d(out_plane, affine=True),
        )

    def forward(self, x):
        return self.main(x)


class FAM(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.merge = BasicConv(channel * 2, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))
