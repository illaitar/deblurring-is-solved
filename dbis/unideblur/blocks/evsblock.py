"""EVSBlock of UniDeblur-L (util_basicblock.py): transpose (idx even) or flip H and W (idx odd) the map, which the
authors never undo, then LayerNorm (mean and variance, eps 1e-6) + SS2D over the whole map, LayerNorm + EDFFN (gated
FFN with a learned filter on the FFT of 8x8 patches). Names as the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import LayerNorm
from .ss2d import SS2D


class EDFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.patch_size = 8
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.fft = nn.Parameter(torch.ones(dim, 1, 1, 8, 5))

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = self.project_out(F.gelu(x1) * x2)
        b, c, h, w = x.shape
        p = self.patch_size
        x = F.pad(x, (0, -w % p, 0, -h % p), mode="reflect")
        H, W = x.shape[-2:]
        xp = x.view(b, c, H // p, p, W // p, p).permute(0, 1, 2, 4, 3, 5)
        xp = torch.fft.irfft2(torch.fft.rfft2(xp.float()) * self.fft, s=(p, p))
        x = xp.permute(0, 1, 2, 4, 3, 5).reshape(b, c, H, W)
        return x[:, :, :h, :w]


class EVSBlock(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=3, bias=False, idx=0):
        super().__init__()
        self.idx = idx
        self.norm1 = LayerNorm(dim, eps=1e-6)
        self.attn = SS2D(d_model=dim)
        self.norm2 = LayerNorm(dim, eps=1e-6)
        self.ffn = EDFFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        if self.idx % 2 == 1:
            x = torch.flip(x, dims=(-2, -1)).contiguous()
        else:
            x = torch.transpose(x, -2, -1).contiguous()
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


def orient(x, n):
    """Undo the transposes and flips that n EVSBlocks (idx 0..n-1) leave on a feature map."""
    if (n + 1) // 2 % 2:
        x = x.transpose(-2, -1)
    if n // 2 % 2:
        x = x.flip(-2, -1)
    return x
