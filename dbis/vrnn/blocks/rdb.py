"""Convolutions, the residual dense block (RDB) and the middle network of RDBs (RDNet) of VRNN (VRNN.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv1x1(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=1, stride=stride, padding=0, bias=True)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=True)


def conv5x5(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=5, stride=stride, padding=2, bias=True)


class dense_layer(nn.Module):  # noqa: N801  (the authors' name, kept for the weight names)
    def __init__(self, cin, growth):
        super().__init__()
        self.conv = conv3x3(cin, growth)

    def forward(self, x):
        return torch.cat((x, F.relu(self.conv(x))), 1)


class RDB(nn.Module):
    """Residual dense block: num_layer dense 3x3 layers, a 1x1 back to in_channels, plus the input."""

    def __init__(self, in_channels, growthRate, num_layer):  # noqa: N803
        super().__init__()
        c, mods = in_channels, []
        for _ in range(num_layer):
            mods.append(dense_layer(c, growthRate))
            c += growthRate
        self.dense_layers = nn.Sequential(*mods)
        self.conv1x1 = conv1x1(c, in_channels)

    def forward(self, x):
        return self.conv1x1(self.dense_layers(x)) + x


class RDNet(nn.Module):
    """num_blocks RDBs in a chain; their outputs concatenated, a 1x1 and a 3x3 conv."""

    def __init__(self, in_channels, growthRate, num_layer, num_blocks):  # noqa: N803
        super().__init__()
        self.num_blocks = num_blocks
        self.RDBs = nn.ModuleList([RDB(in_channels, growthRate, num_layer) for _ in range(num_blocks)])
        self.conv1x1 = conv1x1(num_blocks * in_channels, in_channels)
        self.conv3x3 = conv3x3(in_channels, in_channels)

    def forward(self, x):
        out, h = [], x
        for blk in self.RDBs:
            h = blk(h)
            out.append(h)
        return self.conv3x3(self.conv1x1(torch.cat(out, dim=1)))
