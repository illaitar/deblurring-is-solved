"""The two frequency-domain parts of FFTformer, on 8x8 patches: DFFN (discriminative frequency feed-forward, a learned
filter on the patch spectrum) and FSAS (frequency self-attention: q * k as a product of patch spectra)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import LayerNorm


def to_patches(x, p):
    """b c (h p) (w p) -> b c h w p p (a view, as einops.rearrange gives)."""
    b, c, H, W = x.shape
    return x.view(b, c, H // p, p, W // p, p).permute(0, 1, 2, 4, 3, 5)


def from_patches(x):
    """b c h w p p -> b c (h p) (w p)."""
    b, c, h, w, p1, p2 = x.shape
    return x.permute(0, 1, 2, 4, 3, 5).reshape(b, c, h * p1, w * p2)


class DFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.patch_size = 8
        self.dim = dim
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.fft = nn.Parameter(torch.ones((hidden * 2, 1, 1, self.patch_size, self.patch_size // 2 + 1)))
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        p = self.patch_size
        x = self.project_in(x)
        xf = torch.fft.rfft2(to_patches(x, p).float()) * self.fft
        x = from_patches(torch.fft.irfft2(xf, s=(p, p)))
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class FSAS(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.to_hidden = nn.Conv2d(dim, dim * 6, kernel_size=1, bias=bias)
        self.to_hidden_dw = nn.Conv2d(dim * 6, dim * 6, 3, 1, 1, groups=dim * 6, bias=bias)
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm = LayerNorm(dim * 2, "WithBias")
        self.patch_size = 8

    def forward(self, x):
        p = self.patch_size
        q, k, v = self.to_hidden_dw(self.to_hidden(x)).chunk(3, dim=1)
        qf = torch.fft.rfft2(to_patches(q, p).float())
        kf = torch.fft.rfft2(to_patches(k, p).float())
        out = from_patches(torch.fft.irfft2(qf * kf, s=(p, p)))
        return self.project_out(v * self.norm(out))
