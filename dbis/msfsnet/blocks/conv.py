"""Plain convolution parts of MSFS-Net (models/layers.py of the authors): default_conv, BasicConv, ResBlock, EBlock
(eight residual blocks) and DownBlock (stride-2 conv + LeakyReLU)."""
import math

import torch.nn as nn


def default_conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias)


class BasicConv(nn.Module):
    """Conv (-> ReLU); the authors' norm / transpose options are unused by MSFS-Net."""

    def __init__(self, in_channel, out_channel, kernel_size, stride=1, bias=True, relu=True):
        super().__init__()
        layers = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(BasicConv(c, c, 3, relu=True), BasicConv(c, c, 3, relu=False))

    def forward(self, x):
        return self.main(x) + x


class EBlock(nn.Module):
    def __init__(self, c, num_res=8):
        super().__init__()
        self.layers = nn.Sequential(*[ResBlock(c) for _ in range(num_res)])

    def forward(self, x):
        return self.layers(x)


class DownBlock(nn.Module):
    def __init__(self, scale, in_channels, nfeat):
        super().__init__()
        blocks = [nn.Sequential(nn.Conv2d(in_channels, nfeat, 3, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True))]
        for _ in range(1, int(math.log2(scale))):
            blocks.append(nn.Sequential(nn.Conv2d(nfeat, nfeat, 3, 2, 1, bias=False), nn.LeakyReLU(0.2, inplace=True)))
        self.dual_module = nn.Sequential(*blocks)

    def forward(self, x):
        return self.dual_module(x)
