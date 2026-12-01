"""The Restormer TransformerBlock: LayerNorm over channels, MDTA (transposed attention) and GDFN (gated dconv FFN),
with the authors' module and weight names (basicsr/models/archs/restormer_arch.py).

Variant switches (DCPT's copy of the architecture, basicsr/archs/restormer_arch.py of MILab-PKU/dcpt):
  bias_free  LayerNorm without bias (DCPT: "BiasFree"; Restormer and ID-Blau: "WithBias")
  eps        LayerNorm epsilon (1e-5 Restormer, 1e-6 DCPT)
  attn       "softmax" (Restormer) or "relu" (DCPT replaces the softmax of the attention map by a ReLU)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """Normalises each pixel over its channels (authors: rearrange to b (h w) c, then mean/var over c)."""

    def __init__(self, dim, bias_free=False, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.bias_free = bias_free
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = None if bias_free else nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.reshape(b, c, h * w).transpose(1, 2).reshape(b, h * w, c)      # = rearrange 'b c h w -> b (h w) c'
        sigma = t.var(-1, keepdim=True, unbiased=False)
        if self.bias_free:
            t = t / torch.sqrt(sigma + self.eps) * self.weight
        else:
            mu = t.mean(-1, keepdim=True)
            t = (t - mu) / torch.sqrt(sigma + self.eps) * self.weight + self.bias
        return t.transpose(1, 2).reshape(b, c, h, w)


class FeedForward(nn.Module):
    """GDFN: 1x1 to 2 x hidden, 3x3 depthwise, GELU(x1) * x2, 1x1 back."""

    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super().__init__()
        hid = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, 1, 1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    """MDTA: attention across channels (a c x c map per head), L2-normalised q, k and a learned temperature."""

    def __init__(self, dim, num_heads, bias=False, attn="softmax"):
        super().__init__()
        self.num_heads = num_heads
        self.act = attn
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.num_heads, c // self.num_heads, h * w) for t in (q, k, v))
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        a = (q @ k.transpose(-2, -1)) * self.temperature
        a = a.softmax(dim=-1) if self.act == "softmax" else F.relu(a)
        return self.project_out((a @ v).reshape(b, c, h, w))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66, bias=False, bias_free=False, eps=1e-5,
                 attn="softmax"):
        super().__init__()
        self.norm1 = LayerNorm(dim, bias_free, eps)
        self.attn = Attention(dim, num_heads, bias, attn)
        self.norm2 = LayerNorm(dim, bias_free, eps)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
