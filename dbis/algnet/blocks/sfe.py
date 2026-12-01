"""Shallow feature extraction of the downscaled inputs (algnet.py SFE, BasicConv) and the merge into the encoder (FAM)."""
import torch
import torch.nn as nn


class BasicConv(nn.Module):
    def __init__(self, cin, cout, kernel_size, relu=True):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, kernel_size, padding=kernel_size // 2)]
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class SFE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(3, c // 4, 3), BasicConv(c // 4, c // 2, 1), BasicConv(c // 2, c // 2, 3),
            BasicConv(c // 2, c, 1, relu=False), nn.InstanceNorm2d(c, affine=True))

    def forward(self, x):
        return self.main(x)


class FAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.merge = nn.Conv2d(2 * c, c, 1)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], 1))
