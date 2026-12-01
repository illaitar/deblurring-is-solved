"""The stages of SFNet (the authors' Motion_deblurring/models/SFNet.py): encoder/decoder stages of ResBlocks, the
shallow convolution module of the input pyramid (SCM) and the feature merge (FAM)."""
import torch
import torch.nn as nn

from .layers import BasicConv, ResBlock


class EBlock(nn.Module):
    """num_res ResBlocks, the last one with the dynamic frequency filters (DBlock is the same)."""

    def __init__(self, out_channel, num_res, tlc):
        super().__init__()
        layers = [ResBlock(out_channel, out_channel, tlc) for _ in range(num_res - 1)]
        layers.append(ResBlock(out_channel, out_channel, tlc, filter=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


DBlock = EBlock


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
