"""The reversible sub-decoder of RevD (authors' UniDecoder / Level_Decoder / Fusion_DecoderV1, non-reversible test
pass) and the exit classifier of AdaRevD (Classifier)."""
import math

import torch
import torch.nn as nn

from .fcnaf import FCNAFBlock
from .norm import LayerNorm


class Fusion(nn.Module):
    """Fusion_DecoderV1: up(coarser level) + down(finer level of the previous decoder), level 3: up only."""

    def __init__(self, level, channels):
        super().__init__()
        self.level = level
        self.down = nn.Sequential(nn.Conv2d(channels[level + 1], channels[level], 2, 2),
                                  LayerNorm(channels[level])) if level in (0, 1, 2) else nn.Identity()
        self.up = nn.Sequential(nn.Conv2d(channels[level] * 2, channels[level] * 4, 1, bias=False), nn.PixelShuffle(2))

    def forward(self, c_down, c_up):
        if self.level == 3:
            return self.up(c_down)
        return self.down(c_up) + self.up(c_down)


class LevelDecoder(nn.Module):
    def __init__(self, level, channels, layers):
        super().__init__()
        self.fusion = Fusion(level, channels)
        self.blocks = nn.Sequential(*[FCNAFBlock(channels[level]) for _ in range(layers[level])])

    def forward(self, x, c):
        return self.blocks(self.fusion(x, c))


class UniDecoder(nn.Module):
    """channels from coarse to fine, e.g. (512, 256, 128, 64)."""

    def __init__(self, channels, layers=(1, 1, 1, 1)):
        super().__init__()
        for i in range(4):
            setattr(self, f"alpha{i}", nn.Parameter(0.5 * torch.ones((1, channels[i], 1, 1))))
            setattr(self, f"level{i}", LevelDecoder(i, channels, layers))

    @staticmethod
    def _clamp(a):                 # the authors' _clamp_abs(alpha, 1e-3), applied without writing the parameter
        return a.sign() * a.abs().clamp(1e-3)

    def forward(self, x, c0, c1, c2, c3):
        c0 = self._clamp(self.alpha0) * c0 + self.level0(x, c1)
        c1 = self._clamp(self.alpha1) * c1 + self.level1(c0, c2)
        c2 = self._clamp(self.alpha2) * c2 + self.level2(c1, c3)
        c3 = self._clamp(self.alpha3) * c3 + self.level3(c2, None)
        return c0, c1, c2, c3


class Classifier(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.LayerNorm(in_channels, eps=1e-6), nn.Linear(in_channels, in_channels // 2),
                                        nn.GELU(), nn.Linear(in_channels // 2, num_classes))
        self.alpha = nn.Parameter(torch.ones((1, num_classes)) / math.sqrt(num_classes))

    def forward(self, x):
        x = self.avgpool(x)
        return self.classifier(x.view(x.size(0), -1)) * self.alpha
