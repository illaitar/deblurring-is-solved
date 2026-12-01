"""The GhostNet-1.0x backbone blocks (timm 0.4.12 models/ghostnet.py, the version the authors pin): GhostModule with
BatchNorm, squeeze-excite with a hard-sigmoid gate, GhostBottleneck. Every BatchNorm normalises with the statistics of
the current input (track_running_stats=False): the authors' test_metrics.py never calls eval(), so their inference
runs the generator in train mode."""
import math

import torch
import torch.nn as nn


def make_divisible(v, divisor=8, min_value=None, round_limit=0.9):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < round_limit * v:
        new_v += divisor
    return new_v


def bn(c):
    return nn.BatchNorm2d(c, track_running_stats=False)


class GhostModuleBN(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            bn(init_channels), nn.ReLU(inplace=True) if relu else nn.Sequential())
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
            bn(new_channels), nn.ReLU(inplace=True) if relu else nn.Sequential())

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        return torch.cat([x1, x2], dim=1)[:, :self.oup]


class SqueezeExcite(nn.Module):
    def __init__(self, c, rd_ratio):
        super().__init__()
        rd = make_divisible(c * rd_ratio, divisor=4)
        self.conv_reduce = nn.Conv2d(c, rd, 1, bias=True)
        self.act1 = nn.ReLU(inplace=True)
        self.conv_expand = nn.Conv2d(rd, c, 1, bias=True)
        self.gate = nn.Hardsigmoid()

    def forward(self, x):
        s = self.conv_expand(self.act1(self.conv_reduce(x.mean((2, 3), keepdim=True))))
        return x * self.gate(s)


class GhostBottleneck(nn.Module):
    def __init__(self, in_chs, mid_chs, out_chs, dw_kernel_size=3, stride=1, se_ratio=0.0):
        super().__init__()
        self.stride = stride
        self.ghost1 = GhostModuleBN(in_chs, mid_chs, relu=True)
        if stride > 1:
            self.conv_dw = nn.Conv2d(mid_chs, mid_chs, dw_kernel_size, stride=stride,
                                     padding=(dw_kernel_size - 1) // 2, groups=mid_chs, bias=False)
            self.bn_dw = bn(mid_chs)
        else:
            self.conv_dw = None
            self.bn_dw = None
        self.se = SqueezeExcite(mid_chs, se_ratio) if se_ratio else None
        self.ghost2 = GhostModuleBN(mid_chs, out_chs, relu=False)
        if in_chs == out_chs and stride == 1:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, in_chs, dw_kernel_size, stride=stride, padding=(dw_kernel_size - 1) // 2,
                          groups=in_chs, bias=False),
                bn(in_chs), nn.Conv2d(in_chs, out_chs, 1, bias=False), bn(out_chs))

    def forward(self, x):
        y = self.ghost1(x)
        if self.conv_dw is not None:
            y = self.bn_dw(self.conv_dw(y))
        if self.se is not None:
            y = self.se(y)
        return self.ghost2(y) + self.shortcut(x)


# k, expansion, channels, SE ratio, stride (timm _create_ghostnet, ghostnet_100); stages 0..7 (stage 8 is unused)
CFGS = [
    [[3, 16, 16, 0, 1]],
    [[3, 48, 24, 0, 2]],
    [[3, 72, 24, 0, 1]],
    [[5, 72, 40, 0.25, 2]],
    [[5, 120, 40, 0.25, 1]],
    [[3, 240, 80, 0, 2]],
    [[3, 200, 80, 0, 1], [3, 184, 80, 0, 1], [3, 184, 80, 0, 1], [3, 480, 112, 0.25, 1], [3, 672, 112, 0.25, 1]],
    [[5, 672, 160, 0.25, 2]],
]


class GhostNetFeatures(nn.Module):
    """timm.create_model('ghostnet_100', features_only=True) up to blocks_7 (module names kept: conv_stem, bn1,
    blocks_0 ... blocks_7)."""

    def __init__(self, width=1.0):
        super().__init__()
        stem = make_divisible(16 * width, 4)
        self.conv_stem = nn.Conv2d(3, stem, 3, 2, 1, bias=False)
        self.bn1 = bn(stem)
        self.act1 = nn.ReLU(inplace=True)
        prev = stem
        for i, cfg in enumerate(CFGS):
            layers = []
            for k, e, c, se, s in cfg:
                out = make_divisible(c * width, 4)
                layers.append(GhostBottleneck(prev, make_divisible(e * width, 4), out, k, s, se_ratio=se))
                prev = out
            setattr(self, f"blocks_{i}", nn.Sequential(*layers))
