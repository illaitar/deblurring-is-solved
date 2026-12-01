"""Convolutions and the residual blocks of MemDeblur (model/modules/modules.py of the authors, from mmediting)."""
import torch
import torch.nn as nn


def conv1x1(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=1, stride=stride, padding=0, bias=True)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=True)


def conv5x5(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=5, stride=stride, padding=2, bias=True)


def lrelu():
    return nn.LeakyReLU(negative_slope=0.1, inplace=True)


class ResidualBlockNoBN(nn.Module):
    """x + conv2(relu(conv1(x)))."""

    def __init__(self, mid_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * 1.0


def make_layer(num_blocks, mid_channels):
    return nn.Sequential(*[ResidualBlockNoBN(mid_channels) for _ in range(num_blocks)])


class ResidualBlocksWithInputConv(nn.Module):
    def __init__(self, in_channels, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, 1, 1, bias=True), lrelu(),
                                  make_layer(num_blocks, out_channels))

    def forward(self, feat):
        return self.main(feat)


class ResidualBlocksWithoutInputConv(nn.Module):
    def __init__(self, out_channels=64, num_blocks=30):
        super().__init__()
        self.main = nn.Sequential(make_layer(num_blocks, out_channels))

    def forward(self, feat):
        return self.main(feat)


class DenseLayer(nn.Module):
    """dense_layer of the authors: cat(x, relu(conv3x3(x)))."""

    def __init__(self, cin, growth):
        super().__init__()
        self.conv = conv3x3(cin, growth)
        self.relu = nn.ReLU()

    def forward(self, x):
        return torch.cat((x, self.relu(self.conv(x))), 1)


class RDB(nn.Module):
    """Residual dense block."""

    def __init__(self, cin, growth, num_layer):
        super().__init__()
        layers, c = [], cin
        for _ in range(num_layer):
            layers.append(DenseLayer(c, growth))
            c += growth
        self.dense_layers = nn.Sequential(*layers)
        self.conv1x1 = conv1x1(c, cin)

    def forward(self, x):
        out = self.conv1x1(self.dense_layers(x))
        out += x
        return out


class RDB_DS(nn.Module):  # noqa: N801  (the authors' name)
    """RDB, then a stride-2 5x5 conv to 4x the channels."""

    def __init__(self, cin, growth, num_layer):
        super().__init__()
        self.rdb = RDB(cin, growth, num_layer)
        self.down_sampling = conv5x5(cin, 4 * cin, stride=2)

    def forward(self, x):
        return self.down_sampling(self.rdb(x))
