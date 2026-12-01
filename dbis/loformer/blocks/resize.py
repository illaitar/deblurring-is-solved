"""Down- and upsampling of LoFormer (the authors' Downsample / Upsample): 3x3 conv to half the channels + pixel
unshuffle; 3x3 conv to twice the channels + pixel shuffle."""
import torch.nn as nn
import torch.nn.functional as F


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False))

    def forward(self, x):
        return F.pixel_unshuffle(self.body(x), 2)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)
