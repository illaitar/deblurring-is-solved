"""The ALGNet block (algnet.py BasicBlock): norm, 1x1, 3x3 depthwise, gate, then a global branch (Glayer: Mamba over
all pixels) and a local branch (Llayer: channel attention, global mean or the TLC window mean), mixed per channel;
then norm, 1x1, gate, 1x1 scaled by beta."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import Mamba


class LayerNorm2d(nn.Module):
    """NAFNet LayerNorm2d (channels of an NCHW tensor), as the benchmark adapter supplies it to algnet.py."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        return self.weight.view(1, -1, 1, 1) * ((x - mu) / (var + self.eps).sqrt()) + self.bias.view(1, -1, 1, 1)


def window_mean(x, k):
    """TLC mean over the k x k window of every pixel (local_arch AvgPool2d, fast_imp=False): box sums of an integral
    image, the valid part padded back by replication."""
    h, w = x.shape[-2:]
    k1, k2 = min(h, k), min(w, k)
    s = F.pad(x.cumsum(-1).cumsum_(-2), (1, 0, 1, 0))
    out = s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]
    out = out / (k1 * k2)
    return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


class Glayer(nn.Module):
    """LayerNorm over channels and Mamba over the H*W tokens (row-major), always in float32 (autocast off)."""

    def __init__(self, dim, d_state=32, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.mamba = Mamba(dim, d_state, d_conv, expand)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            b, c, h, w = x.shape
            t = self.mamba(self.norm(x.reshape(b, c, h * w).transpose(1, 2)))
            return t.transpose(1, 2).reshape(b, c, h, w)


class Llayer(nn.Module):
    """x * conv1(mean of x), then conv2. k = TLC window (None: global mean)."""

    def __init__(self, c, k=None):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1)
        self.conv2 = nn.Conv2d(c, c, 1)
        self.k = k

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.k is None or (self.k >= h and self.k >= w):
            m = F.adaptive_avg_pool2d(x, 1)
        else:
            m = window_mean(x, self.k)
        return self.conv2(x * self.conv1(m))


class BasicBlock(nn.Module):
    """fast=True (dbisf): the forward of blocks/fast.py on tensors folded from the same weights (fast.prepare)."""

    def __init__(self, c, k=None, fast=False):
        super().__init__()
        self.fast = fast
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.g_layer = Glayer(c)
        self.l_layer = Llayer(c, k)
        self.inside_all = nn.Parameter(torch.zeros(c, 1, 1))
        self.lamb_g = nn.Parameter(torch.zeros(c))
        self.lamb_l = nn.Parameter(torch.zeros(c))

    def forward(self, inp):
        if self.fast:
            from . import fast as FB
            if not getattr(self, "f_ready", False):
                FB.prepare(self)
            return FB.forward(self, inp)
        a, b = self.conv2(self.conv1(self.norm1(inp))).chunk(2, 1)
        x = a * b
        x_g = self.g_layer(x) * (self.inside_all + 1.0) * self.lamb_g[None, :, None, None]
        x_l = self.l_layer(x) * self.lamb_l[None, :, None, None]
        y = inp + (x_g + x_l)
        a, b = self.conv4(self.norm2(y)).chunk(2, 1)
        return y + self.conv5(a * b) * self.beta
