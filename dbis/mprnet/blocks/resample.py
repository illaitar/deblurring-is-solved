"""Bilinear resizing + 1x1 conv modules of MPRNet (DownSample, UpSample, SkipUpSample)."""
import torch.nn as nn


class DownSample(nn.Module):
    def __init__(self, cin, s):
        super().__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode="bilinear", align_corners=False),
                                  nn.Conv2d(cin, cin + s, 1, bias=False))

    def forward(self, x):
        return self.down(x)


class UpSample(nn.Module):
    def __init__(self, cin, s):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(cin + s, cin, 1, bias=False))

    def forward(self, x):
        return self.up(x)


class SkipUpSample(UpSample):
    def forward(self, x, y):
        return self.up(x) + y
