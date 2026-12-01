"""The stages of ConvIR (Motion_Deblurring/models/ConvIR.py of the authors): EBlock, DBlock (num_res ResBlocks, the
last one with the multi-scale dynamic filter), SCM (shallow features of the downscaled input), FAM (merge conv)."""
import torch
import torch.nn as nn

from .layers import BasicConv, ResBlock


class EBlock(nn.Module):
    def __init__(self, out_channel, num_res=8):
        super().__init__()
        layers = [ResBlock(out_channel, out_channel) for _ in range(num_res - 1)]
        layers.append(ResBlock(out_channel, out_channel, filter=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DBlock(EBlock):
    pass


class SCM(nn.Module):
    def __init__(self, out_plane):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(3, out_plane // 4, 3, 1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, 1, 1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, 3, 1, relu=True),
            BasicConv(out_plane // 2, out_plane, 1, 1, relu=False),
            nn.InstanceNorm2d(out_plane, affine=True))

    def forward(self, x):
        return self.main(x)


class FAM(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.merge = BasicConv(channel * 2, channel, 3, 1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))
