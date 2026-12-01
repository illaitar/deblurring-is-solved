"""The AttBlock of BioIR (All_in_One/net/model.py): LayerNorm, the mixer AttModule (P2F = L2H, F2P = H2L) and the
gated FFN. Module and weight names as the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    """Channel LayerNorm on [B, C, H, W] (the authors go through b (h w) c with einops)."""

    def __init__(self, dim):
        super().__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return y.reshape(b, h, w, c).permute(0, 3, 1, 2)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class L2H(nn.Module):
    """P2F: a 3x3 kernel per pixel from the correlation with a 16x16 pooled map, applied to the channel mean."""

    def __init__(self, dim):
        super().__init__()
        self.r, self.kernel = 16, 3
        self.conv = nn.Conv2d(self.r ** 2, self.kernel ** 2, 1)
        self.pad = nn.ReflectionPad2d(self.kernel // 2)

    def forward(self, low, high):
        shortcut = high
        low = F.adaptive_avg_pool2d(low, (self.r, self.r)).view(*low.shape[:2], -1)
        weights = self.conv(torch.einsum("nchw, ncs->nshw", high, low)).unsqueeze(1)
        high = torch.mean(high, dim=1, keepdim=True)
        n, _, h, w = high.shape
        high = F.unfold(self.pad(high), kernel_size=self.kernel).reshape(n, 1, self.kernel ** 2, h, w)
        return shortcut * (1 + torch.sum(high * weights, dim=2))


class H2L(nn.Module):
    """F2P: a 5x5 kernel per pixel from a 7x7 depthwise conv, applied to the channel mean."""

    def __init__(self, dim, kernel_size=5):
        super().__init__()
        self.kernel_size, self.dw_k = kernel_size, 7
        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.dw = nn.Conv2d(dim, dim, self.dw_k, padding=self.dw_k // 2, groups=dim)
        self.cv2 = nn.Conv2d(dim, kernel_size ** 2, 1)

    def forward(self, low, high):
        high = self.dw(high)
        low = low * (high + 1)
        shortcut = low
        n, _, h, w = low.shape
        k2 = self.kernel_size ** 2
        low = F.unfold(self.pad(torch.mean(low, dim=1, keepdim=True)), kernel_size=self.kernel_size).reshape(n, 1, k2, h, w)
        weight = self.cv2(high).reshape(n, 1, k2, h, w)
        return shortcut + torch.sum(low * weight, dim=2)


class AttModule(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.dw = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=bias)
        self.l2h = L2H(dim)
        self.h2l = H2L(dim)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dw(self.conv(x)).chunk(2, dim=1)
        x2_ = self.l2h(x1, x2)
        x1 = self.h2l(x1, x2)
        return self.project_out(x1 * x2_)


class AttBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=3, bias=False):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = AttModule(dim, bias)
        self.norm2 = LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
