"""Shared parts of MLWNet: LayerNorm2d (authors' arch_util.py, forward only) and the channel-attention pool, global or
the TLC window mean of the authors' local_arch.py AvgPool2d (Chu et al., ECCV 2022)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        c = x.shape[1]
        return self.weight.view(1, c, 1, 1) * y + self.bias.view(1, c, 1, 1)


class Pool(nn.Module):
    """k None: global average (AdaptiveAvgPool2d(1)). k int: mean over the k x k window of every pixel as the authors'
    AvgPool2d computes it (integral image, valid part replicate-padded back); global when k covers the map."""

    def __init__(self, k=None):
        super().__init__()
        self.k = k

    def forward(self, x):
        h, w = x.shape[-2:]
        k = self.k
        if k is None or (k >= h and k >= w):
            return F.adaptive_avg_pool2d(x, 1)
        k1, k2 = min(h, k), min(w, k)
        s = F.pad(x.cumsum(dim=-1).cumsum_(dim=-2), (1, 0, 1, 0))
        out = (s[:, :, k1:, k2:] + s[:, :, :-k1, :-k2] - s[:, :, :-k1, k2:] - s[:, :, k1:, :-k2]) / (k1 * k2)
        dh, dw = h - out.shape[-2], w - out.shape[-1]
        return F.pad(out, (dw // 2, (dw + 1) // 2, dh // 2, (dh + 1) // 2), mode="replicate")


def tlc_window(tlc, scale, train=256, base=384):
    """Window at 1 / 2**scale for MLWNet_Local(base_size=base, train_size=train): the authors' dry run sets
    kernel = (train >> scale) * base // train."""
    return None if not tlc else (train >> scale) * base // train
