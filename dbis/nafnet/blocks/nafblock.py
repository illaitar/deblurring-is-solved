"""The NAFBlock (Chen et al., ECCV 2022), its normalisation without scale and shift (folded into the next conv) and
the window mean of TLC (Chu et al., ECCV 2022), exact or on a cell map (dbisf).
Block.tokens(): the same block on channels-last token maps [B, H, W, C] (dbisf, layout "nhwc"): 1x1 convs as matrix
products, normalisation statistics in float32, the depthwise 3x3 as nine shifted sums under torch.compile."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(x, eps=1e-6):
    """LayerNorm over the channels of an NCHW tensor, without scale and shift (folded into the next conv)."""
    mu = x.mean(1, keepdim=True)
    var = (x - mu).pow(2).mean(1, keepdim=True)
    return (x - mu) / (var + eps).sqrt()


def norm_tokens(x, eps=1e-6):
    """norm() over the last dimension of a token map, statistics in float32, the result in the input's dtype."""
    x32 = x.float()
    mu = x32.mean(-1, keepdim=True)
    d = x32 - mu
    return (d * torch.rsqrt(d.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


SHIFTED_SUMS = False     # True: nine shifted sums under torch.compile (2.7x slower than cudnn's kernel on NAFNet-32)


def dw3x3_tokens(x, conv):
    """Depthwise 3x3 conv (zero padding 1) of a token map [B, H, W, C]: cudnn's channels-last depthwise conv on the
    NCHW view of the same memory (or nine shifted sums under torch.compile, SHIFTED_SUMS)."""
    if not (SHIFTED_SUMS and torch.compiler.is_compiling()):
        return F.conv2d(x.permute(0, 3, 1, 2), conv.weight.to(x.dtype), conv.bias.to(x.dtype), padding=1,
                        groups=conv.groups).permute(0, 2, 3, 1)
    h, w = x.shape[1:3]
    p = F.pad(x, (0, 0, 1, 1, 1, 1))
    k = conv.weight.to(x.dtype).view(-1, 9)
    out = conv.bias.to(x.dtype)
    for i in range(3):
        for j in range(3):
            out = out + p[:, i:i + h, j:j + w, :] * k[:, 3 * i + j]
    return out


def window_mean(x, k):
    """Mean over the k x k window of every pixel, as the authors compute it: box sums from an integral image, the valid
    part padded back to the input size by replication."""
    h, w = x.shape[-2:]
    k1, k2 = min(h, k), min(w, k)
    s = F.pad(x.cumsum(-1).cumsum_(-2), (1, 0, 1, 0))
    out = (s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]) / (k1 * k2)
    return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


def cell(k, h, w, rmax=8):
    """Cell size for dbisf: the largest of 8, 4, 2 (at most rmax) that divides the map and keeps at least 12 cells per
    window; 1 = exact."""
    return next((r for r in (8, 4, 2) if r <= rmax and k // r >= 12 and h % r == 0 and w % r == 0), 1)


def _lin(conv):
    """The (weight, bias) of a 1x1 conv as a linear layer."""
    return conv.weight.view(conv.out_channels, conv.in_channels), conv.bias


class Block(nn.Module):
    """NAFBlock: norm, 1x1 conv, 3x3 depthwise conv, gate, channel attention, 1x1 conv; then norm, 1x1, gate, 1x1."""

    def __init__(self, c, k=None, fast=False):
        super().__init__()
        self.conv1 = nn.Conv2d(c, 2 * c, 1)
        self.conv2 = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.sca = nn.Conv2d(c, c, 1)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.k, self.fast = k, fast

    def attention(self, x):
        h, w = x.shape[-2:]
        if self.k is None or (self.k >= h and self.k >= w):
            return self.sca(F.adaptive_avg_pool2d(x, 1))
        r = cell(self.k, h, w, getattr(self, "rmax", 8)) if self.fast else 1
        if r == 1:
            return self.sca(window_mean(x, self.k))
        a = self.sca(window_mean(F.avg_pool2d(x, r), self.k // r))
        return F.interpolate(a, scale_factor=r, mode="bilinear", align_corners=False)

    def forward(self, inp):
        a, b = self.conv2(self.conv1(norm(inp))).chunk(2, 1)
        x = a * b
        y = inp + self.conv3(x * self.attention(x))
        a, b = self.conv4(norm(y)).chunk(2, 1)
        return y + self.conv5(a * b)

    def tokens(self, inp):
        """forward() on a token map [B, H, W, C] (the same weights): dbisf with layout "nhwc"."""
        h, w = inp.shape[1:3]
        u = dw3x3_tokens(F.linear(norm_tokens(inp), *_lin(self.conv1)), self.conv2)
        a, b = u.chunk(2, -1)
        x = a * b
        if self.k is None or (self.k >= h and self.k >= w):
            att = F.linear(x.mean((1, 2), keepdim=True), *_lin(self.sca))
        else:
            att = self.attention(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        y = inp + F.linear(x * att, *_lin(self.conv3))
        a, b = F.linear(norm_tokens(y), *_lin(self.conv4)).chunk(2, -1)
        return y + F.linear(a * b, *_lin(self.conv5))
