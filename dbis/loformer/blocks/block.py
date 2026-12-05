"""The LoFormer block (authors' TransformerBlock_2b of LoFormer_arch.py, configuration cs = "channel_mlp"):
two TransformerBlocks, each = whole-map DCT -> LayerNorm -> local channel attention in 8 x 8 windows of the DCT map,
gated by an MLP over the 64 positions of the window -> residual in the DCT domain -> inverse DCT -> LayerNorm ->
gated depthwise FFN (Restormer's GDFN). ln_eps: the LayerNorm epsilon (authors 1e-5, UniMotionDeblur fork 1e-6)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dct import DCT2x, IDCT2x
from .norm import LayerNorm


def pad_reflect(x, m):
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % m, 0, -h % m), mode="reflect")


class Attention(nn.Module):
    """Channel attention inside non-overlapping window x window blocks (reflect-padded to a multiple of the window),
    times mlp(v) (a Linear + GELU over the window positions)."""

    def __init__(self, dim, num_heads, bias, window_size=8):
        super().__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        n = window_size ** 2
        self.mlp = nn.Sequential(nn.Linear(n, n, bias=True), nn.GELU())
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.temperature = nn.Parameter(torch.empty(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def get_attn(self, qkv):
        H, W = qkv.shape[-2:]
        ws, hd = self.window_size, self.num_heads
        qkv = pad_reflect(qkv, ws)
        b, c3, Hx, Wx = qkv.shape
        c = c3 // (3 * hd)
        h1, w1 = Hx // ws, Wx // ws
        qkv = qkv.view(b, 3, hd, c, h1, ws, w1, ws).permute(1, 0, 4, 6, 2, 3, 5, 7).reshape(3, b * h1 * w1, hd, c, ws * ws)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = out * self.mlp(v)
        out = out.reshape(b, h1, w1, hd, c, ws, ws).permute(0, 3, 4, 1, 5, 2, 6).reshape(b, hd * c, Hx, Wx)
        return out[:, :, :H, :W]

    def forward(self, x):
        return self.project_out(self.get_attn(self.qkv_dwconv(self.qkv(x))))


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=bias)
        self.act = nn.GELU()
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, stride=1, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(self.act(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, window_size=8, ln_eps=1e-5):
        super().__init__()
        self.dct = DCT2x()
        self.idct = IDCT2x()
        self.norm1 = LayerNorm(dim, ln_eps)
        self.attn = nn.Sequential(Attention(dim, num_heads, bias, window_size))
        self.norm2 = LayerNorm(dim, ln_eps)
        self.ffn = nn.Sequential(FeedForward(dim, ffn_expansion_factor, bias))

    def forward(self, x):
        x_dct = self.dct(x)
        x_dct = x_dct + self.attn(self.norm1(x_dct))
        x = self.idct(x_dct)
        return x + self.ffn(self.norm2(x))


class LoBlock(nn.Module):
    """The authors' TransformerBlock_2b: two TransformerBlocks (trans1, trans2)."""

    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66, bias=True, window_size=8, ln_eps=1e-5):
        super().__init__()
        self.trans1 = TransformerBlock(dim, num_heads, ffn_expansion_factor, bias, window_size, ln_eps)
        self.trans2 = TransformerBlock(dim, num_heads, ffn_expansion_factor, bias, window_size, ln_eps)

    def forward(self, x):
        return self.trans2(self.trans1(x))
