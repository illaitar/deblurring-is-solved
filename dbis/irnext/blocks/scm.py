"""SCM (shallow features of the downscaled input) and FAM (merge) of IRNeXt."""
import torch
import torch.nn as nn

from .conv import BasicConv


class SCM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(BasicConv(3, c // 4, 3, 1, relu=True), BasicConv(c // 4, c // 2, 1, 1, relu=True),
                                  BasicConv(c // 2, c // 2, 3, 1, relu=True), BasicConv(c // 2, c, 1, 1, relu=False),
                                  nn.InstanceNorm2d(c, affine=True))

    def forward(self, x):
        return self.main(x)


class FAM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.merge = BasicConv(2 * c, c, 3, 1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))
