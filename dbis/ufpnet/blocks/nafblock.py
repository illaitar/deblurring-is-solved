"""The restoration blocks of UFPNet: the NAFBlock of NAFNet, the NAFBlock with kernel attention (UFPNet's
NAFBlock_kernel) and the channel-attention pool, global or the TLC window mean (Chu et al., ECCV 2022)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm over the channels of an NCHW tensor (the authors' LayerNormFunction, forward only)."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class Pool(nn.Module):
    """Mean for the channel attention: global (k None, or k covers the map) or over the k x k window of every pixel,
    as the authors' TLC AvgPool2d computes it (integral image, valid part padded back by replication)."""

    def __init__(self, k=None):
        super().__init__()
        self.k = k

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.k is None or (self.k >= h and self.k >= w):
            return F.adaptive_avg_pool2d(x, 1)
        k1, k2 = min(h, self.k), min(w, self.k)
        s = F.pad(x.cumsum(-1).cumsum_(-2), (1, 0, 1, 0))
        out = (s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]) / (k1 * k2)
        return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


class NAFBlock(nn.Module):
    def __init__(self, c, k=None):
        super().__init__()
        dw = 2 * c
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(Pool(k), nn.Conv2d(dw // 2, dw // 2, 1))
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def body(self, inp, x):
        a, b = self.conv2(self.conv1(self.norm1(x))).chunk(2, 1)
        x = a * b
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        a, b = self.conv4(self.norm2(y)).chunk(2, 1)
        return y + self.conv5(a * b) * self.gamma

    def forward(self, inp):
        return self.body(inp, inp)


class KernelAttention(nn.Module):
    """Features gated by the per-pixel blur kernel (the authors' kernel_attention)."""

    def __init__(self, ks, c):
        super().__init__()
        self.conv_1 = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.conv_kernel = nn.Sequential(nn.Conv2d(ks * ks, c, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(c, c, 3, padding=1), nn.GELU())
        self.conv_2 = nn.Sequential(nn.Conv2d(2 * c, c, 3, padding=1), nn.Sigmoid())

    def forward(self, inp, kernel):
        x = self.conv_1(inp)
        att = self.conv_2(torch.cat([x, self.conv_kernel(kernel)], 1))
        return x * att + inp


class NAFBlockKernel(NAFBlock):
    """NAFBlock whose input first passes the kernel attention; the residual still starts from the block input."""

    def __init__(self, c, k=None, ks=19):
        super().__init__(c, k)
        self.kernel_atttion = KernelAttention(ks, c)       # the authors' spelling, kept for the weight names

    def forward(self, inp, kernel):
        return self.body(inp, self.kernel_atttion(inp, kernel))
