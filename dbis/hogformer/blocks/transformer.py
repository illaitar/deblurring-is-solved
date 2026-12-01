"""The HOGformer TransformerBlock: parameter-free LayerNorm, DHOGSA attention, the FFN_DIFF feed-forward."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import Attention_DHOGSA


class LayerNorm(nn.Module):
    """LayerNorm over the channels without scale and shift (the authors' WithBias_LayerNorm has its weights commented
    out; BiasFree does not subtract the mean)."""

    def __init__(self, dim, LayerNorm_type="WithBias"):
        super().__init__()
        self.bias_free = LayerNorm_type == "BiasFree"

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.reshape(b, c, h * w).transpose(1, 2)              # b (h w) c
        sigma = t.var(-1, keepdim=True, unbiased=False)
        t = t / (sigma + 1e-5).sqrt() if self.bias_free else (t - t.mean(-1, keepdim=True)) / (sigma + 1e-5).sqrt()
        return t.transpose(1, 2).reshape(b, c, h, w)


class ElementScale(nn.Module):
    def __init__(self, embed_dims):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(1, embed_dims, 1, 1))

    def forward(self, x):
        return x * self.scale


class FFN_DIFF(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.667, bias=False):
        super().__init__()
        hf = int(dim * ffn_expansion_factor)
        self.sigma = ElementScale(hf // 4)
        self.decompose = nn.Conv2d(hf // 4, 1, kernel_size=1)
        self.decompose_act = nn.GELU()
        self.project_in = nn.Conv2d(dim, hf * 2, kernel_size=1, bias=bias)
        self.dwconv_5 = nn.Conv2d(hf // 4, hf // 4, 5, 1, 2, groups=hf // 4, bias=bias)
        self.dwconv_dilated2_1 = nn.Conv2d(hf // 4, hf // 4, 3, 1, 2, groups=hf // 4, bias=bias, dilation=2)
        self.p_unshuffle = nn.PixelUnshuffle(2)
        self.p_shuffle = nn.PixelShuffle(2)
        self.project_out = nn.Conv2d(hf, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.p_shuffle(self.project_in(x))           # channel_shuffle with groups=1 is the identity
        x1, x2 = x.chunk(2, dim=1)
        x = F.mish(self.dwconv_dilated2_1(x2)) * self.dwconv_5(x1)
        x = x + self.sigma(x - self.decompose_act(self.decompose(x)))
        return self.project_out(self.p_unshuffle(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.attn_g_spatial = Attention_DHOGSA(dim, num_heads, bias)
        self.norm_g = LayerNorm(dim, LayerNorm_type)
        self.ffn = FFN_DIFF(dim, ffn_expansion_factor, bias)
        self.norm_ff1 = LayerNorm(dim, LayerNorm_type)

    def forward(self, x):
        x = x + self.attn_g_spatial(self.norm_g(x))
        return x + self.ffn(self.norm_ff1(x))
