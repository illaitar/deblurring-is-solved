"""The FPN parts shared by both backbones: the segmentation-style head and the conv + norm + ReLU block."""
import torch.nn as nn
import torch.nn.functional as F

from .norm import InstanceNorm


class FPNHead(nn.Module):
    def __init__(self, cin, cmid, cout):
        super().__init__()
        self.block0 = nn.Conv2d(cin, cmid, 3, padding=1, bias=False)
        self.block1 = nn.Conv2d(cmid, cout, 3, padding=1, bias=False)

    def forward(self, x):
        return F.relu(self.block1(F.relu(self.block0(x))))


def conv_norm_relu(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), InstanceNorm(cout), nn.ReLU())
