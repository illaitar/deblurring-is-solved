"""The stages of MIMO-UNet: EBlock / DBlock (stacks of ResBlocks), SCM (shallow convolutional module on the downscaled
input), FAM (feature attention module) and AFF (asymmetric feature fusion), as models/MIMOUNet.py of the authors."""
import torch
import torch.nn as nn

from .layers import BasicConv, ResBlock


class EBlock(nn.Module):
    def __init__(self, c, num_res=8):
        super().__init__()
        self.layers = nn.Sequential(*[ResBlock(c, c) for _ in range(num_res)])

    def forward(self, x):
        return self.layers(x)


class DBlock(EBlock):
    pass


class AFF(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(BasicConv(cin, cout, 1, 1, relu=True), BasicConv(cout, cout, 3, 1, relu=False))

    def forward(self, x1, x2, x4):
        return self.conv(torch.cat([x1, x2, x4], dim=1))


class SCM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(BasicConv(3, c // 4, 3, 1), BasicConv(c // 4, c // 2, 1, 1),
                                  BasicConv(c // 2, c // 2, 3, 1), BasicConv(c // 2, c - 3, 1, 1))
        self.conv = BasicConv(c, c, 1, 1, relu=False)

    def forward(self, x):
        return self.conv(torch.cat([x, self.main(x)], dim=1))


class FAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.merge = BasicConv(c, c, 3, 1, relu=False)

    def forward(self, x1, x2):
        return x1 + self.merge(x1 * x2)
