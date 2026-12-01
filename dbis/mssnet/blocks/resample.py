"""Resizing modules of MSSNet: bilinear x0.5 / x2 (align_corners=False) followed by a 1x1 conv."""
import torch.nn as nn
import torch.nn.functional as F


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


class DownSample(nn.Module):
    def __init__(self, cin, s):
        super().__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False),
                                  nn.Conv2d(cin, cin + s, 1, bias=False))

    def forward(self, x):
        return self.down(x)


class SkipUpSample(nn.Module):
    def __init__(self, cin, s):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(cin + s, cin, 1, bias=False))

    def forward(self, x, y):
        return self.up(x) + y


class ScaleUpSample(nn.Module):
    def __init__(self, cin):
        super().__init__()
        self.scaleUp = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                     nn.Conv2d(cin, cin, 1, bias=False))

    def forward(self, x):
        return self.scaleUp(x)
