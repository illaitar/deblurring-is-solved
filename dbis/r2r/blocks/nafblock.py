"""The NAFBlock of R2R (NAFNet's block, Chen et al., ECCV 2022, as in net/model_5D.py), its LayerNorm2d and the
channel-attention pooling: global, or the TLC window mean of the authors' R2RLocal (Chu et al., ECCV 2022)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm over the channels of an NCHW tensor (the forward of the authors' LayerNormFunction)."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        c = x.shape[1]
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, c, 1, 1) * y + self.bias.view(1, c, 1, 1)


def window_mean(x, k):
    """Mean over the k x k window of every pixel, as the authors' AvgPool2d (fast_imp=False): box sums from an
    integral image, the valid part padded back to the input size by replication."""
    h, w = x.shape[-2:]
    k1, k2 = min(h, k), min(w, k)
    s = F.pad(x.cumsum(dim=-1).cumsum_(dim=-2), (1, 0, 1, 0))
    out = s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]
    out = out / (k1 * k2)
    _h, _w = out.shape[2:]
    return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


class Pool(nn.Module):
    """Global average (k None) or the TLC window mean of size k (whole map when the window covers it)."""

    def __init__(self, k=None):
        super().__init__()
        self.k = k

    def forward(self, x):
        if self.k is None or (self.k >= x.shape[-2] and self.k >= x.shape[-1]):
            return F.adaptive_avg_pool2d(x, 1)
        return window_mean(x, self.k)


class NAFBlock(nn.Module):
    def __init__(self, c, k=None):
        super().__init__()
        d = 2 * c
        self.conv1 = nn.Conv2d(c, d, 1)
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.conv3 = nn.Conv2d(d // 2, c, 1)
        self.sca = nn.Sequential(Pool(k), nn.Conv2d(d // 2, d // 2, 1))
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        a, b = self.conv2(self.conv1(self.norm1(inp))).chunk(2, dim=1)
        x = a * b
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        a, b = self.conv4(self.norm2(y)).chunk(2, dim=1)
        return y + self.conv5(a * b) * self.gamma
