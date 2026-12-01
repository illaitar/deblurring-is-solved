"""Convolutions and residual dense blocks of MMP-RNN (the authors' model/arches.py and model/MMPRNN.py)."""
import torch
import torch.nn as nn


def conv1x1(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 1, stride=stride, padding=0, bias=True)


def conv3x3(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=True)


def conv5x5(cin, cout, stride=1):
    return nn.Conv2d(cin, cout, 5, stride=stride, padding=2, bias=True)


class DenseLayer(nn.Module):
    """conv3x3 + GELU, concatenated to the input (the authors' dense_layer)."""

    def __init__(self, cin, growth):
        super().__init__()
        self.conv = conv3x3(cin, growth)
        self.act = nn.GELU()

    def forward(self, x):
        return torch.cat((x, self.act(self.conv(x))), 1)


class RDB(nn.Module):
    """Residual dense block: num_layer dense layers, 1x1 conv back to cin, + x (attention options of the authors off)."""

    def __init__(self, cin, growth, num_layer):
        super().__init__()
        layers, c = [], cin
        for _ in range(num_layer):
            layers.append(DenseLayer(c, growth))
            c += growth
        self.dense_layers = nn.Sequential(*layers)
        self.conv1x1 = conv1x1(c, cin)

    def forward(self, x):
        return self.conv1x1(self.dense_layers(x)) + x


class RDNet(nn.Module):
    """num_blocks RDBs, all their outputs concatenated, 1x1 conv, 3x3 conv."""

    def __init__(self, cin, growth, num_layer, num_blocks):
        super().__init__()
        self.RDBs = nn.ModuleList([RDB(cin, growth, num_layer) for _ in range(num_blocks)])
        self.conv1x1 = conv1x1(num_blocks * cin, cin)
        self.conv3x3 = conv3x3(cin, cin)

    def forward(self, x):
        out, h = [], x
        for blk in self.RDBs:
            h = blk(h)
            out.append(h)
        return self.conv3x3(self.conv1x1(torch.cat(out, 1)))


class RDB_DS(nn.Module):
    """RDB, then a 5x5 stride-2 conv."""

    def __init__(self, cin, growth, cout, num_layer):
        super().__init__()
        self.rdb = RDB(cin, growth, num_layer)
        self.down_sampling = conv5x5(cin, cout, stride=2)

    def forward(self, x):
        return self.down_sampling(self.rdb(x))


class CALayer(nn.Module):
    """Channel attention (squeeze and excitation)."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(channel // reduction, channel, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))
