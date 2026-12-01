"""Residual channel-attention blocks (RCAB, from RCAN) of the MSFS-Net latent and decoder, the decoder block DBlock
(RCABs + PixelShuffle upsampler) and the TLC window mean (Chu et al., ECCV 2022, the authors' models/local_arch.py)."""
import torch.nn as nn
import torch.nn.functional as F

from .conv import default_conv


class WindowMean(nn.Module):
    """TLC replacement of the global average pool: the mean over a k x k window. k is fixed as the authors' dry run at
    the 256 px training crop fixes it (feature size there * 384 / 256); computed with the authors' cumulative sums and
    replicate padding back to the input size (AvgPool2d, fast_imp=False, of local_arch.py)."""

    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        n, c, h, w = x.shape
        s = x.cumsum(dim=-1).cumsum_(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        k1, k2 = min(h, self.k), min(w, self.k)
        s1, s2, s3, s4 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:], s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
        out = (s4 + s1 - s2 - s3) / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, window=None):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1) if window is None else WindowMean(window)
        self.conv_du = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1), nn.ReLU(inplace=True),
                                     nn.Conv2d(channel // reduction, channel, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class RCAB(nn.Module):
    def __init__(self, c, window=None):
        super().__init__()
        self.body = nn.Sequential(default_conv(c, c, 3), nn.ReLU(True), default_conv(c, c, 3), CALayer(c, 16, window))

    def forward(self, x):
        return self.body(x) + x


class DBlock(nn.Module):
    """num_rcab RCABs, then conv to 4c + PixelShuffle(2) (the authors' Upsampler, indices 0 and 1 kept)."""

    def __init__(self, c, num_rcab=30, window=None):
        super().__init__()
        self.layers = nn.Sequential(*[RCAB(c, window) for _ in range(num_rcab)])
        self.up = nn.Sequential(default_conv(c, 4 * c, 3), nn.PixelShuffle(2))

    def forward(self, x):
        return self.up(self.layers(x))
