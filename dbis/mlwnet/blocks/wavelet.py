"""The learnable wavelet block of MLWNet (the authors' wavelet_block.py LWN with DWT / IDWT, and MLWNet_arch.py
WaveletBlock), forward only. The 1-D filters dec_lo, dec_hi, rec_lo, rec_hi are learned parameters (2 taps, haar
init); pywt is needed only to initialise them, so here they start as the haar values written out."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import LayerNorm2d, Pool

_S = 1 / math.sqrt(2)


def filt2d(lo, hi):
    """[4, 1, k, k] filters ll, lh, hl, hh from the two 1-D filters (outer products, as construct_2d_filt)."""
    lo, hi = lo.reshape(-1), hi.reshape(-1)
    return torch.stack([torch.outer(lo, lo), torch.outer(hi, lo), torch.outer(lo, hi), torch.outer(hi, hi)], 0)


class LWN(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # haar (pywt filter_bank, flip=True for dec; rec flipped back), shape [1, 2]
        self.dec_lo = nn.Parameter(torch.tensor([[_S, _S]]))
        self.dec_hi = nn.Parameter(torch.tensor([[_S, -_S]]))
        self.rec_lo = nn.Parameter(torch.tensor([[_S, _S]]))
        self.rec_hi = nn.Parameter(torch.tensor([[_S, -_S]]))
        self.conv1 = nn.Conv2d(dim * 4, dim * 6, 1)
        self.conv2 = nn.Conv2d(dim * 6, dim * 6, 7, padding=3, groups=dim * 6)
        self.act = nn.GELU()
        self.conv3 = nn.Conv2d(dim * 6, dim * 4, 1)

    def dwt(self, x):
        b, c, h, w = x.shape
        n = self.dec_lo.shape[-1]
        p = (2 * n - 3) // 2
        x = F.pad(x, [p, p + w % 2, p, p + h % 2], mode="replicate")
        k = filt2d(self.dec_lo, self.dec_hi).repeat(c, 1, 1).unsqueeze(1)
        y = F.conv2d(x, k, stride=2, groups=c)
        y = y.reshape(b, c, 4, *y.shape[-2:])
        return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]

    def idwt(self, ya, yh, yv, yd):
        b, c = ya.shape[:2]
        k = filt2d(self.rec_lo, self.rec_hi).repeat(c, 1, 1).unsqueeze(1)
        x = torch.stack([ya, yh, yv, yd], 2).reshape(b, 4 * c, *ya.shape[-2:])
        x = F.conv_transpose2d(x, k, stride=2, groups=c)
        p = (2 * k.shape[-1] - 3) // 2
        if p > 0:
            x = x[..., p:-p, p:-p]
        return x

    def forward(self, x):
        x = torch.cat(self.dwt(x), dim=1)
        x = self.conv3(self.act(self.conv2(self.conv1(x))))
        return self.idwt(*torch.chunk(x, 4, dim=1))


class WaveletBlock(nn.Module):
    def __init__(self, c, k=None):
        super().__init__()
        self.wavelet_block1 = LWN(c)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(Pool(k), nn.Conv2d(c, c, 1))
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x = self.wavelet_block1(self.norm1(inp))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        a, b = self.conv4(self.norm2(y)).chunk(2, dim=1)
        return y + self.conv5(a * b) * self.gamma
