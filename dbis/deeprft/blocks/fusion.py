"""MIMO-UNet parts used by DeepRFT: SCM (shallow features of a downscaled input), FAM (feature attention merge) and
AFF (asymmetric feature fusion of the three scales)."""
import torch
import torch.nn as nn

from .conv import BasicConv


class SCM(nn.Module):
    def __init__(self, c, cin=3):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(cin, c // 4, 3), BasicConv(c // 4, c // 2, 1),
            BasicConv(c // 2, c // 2, 3), BasicConv(c // 2, c - cin, 1))
        self.conv = BasicConv(c, c, 1, relu=False)

    def forward(self, x):
        return self.conv(torch.cat([x, self.main(x)], dim=1))


class FAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.merge = BasicConv(c, c, 3, relu=False)

    def forward(self, x1, x2):
        return x1 + self.merge(x1 * x2)


class AFF(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(BasicConv(cin, cout, 1), BasicConv(cout, cout, 3, relu=False))

    def forward(self, x1, x2, x4):
        return self.conv(torch.cat([x1, x2, x4], dim=1))
