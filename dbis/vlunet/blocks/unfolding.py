"""The unfolding stage of VLU-Net (net/Final.py): the gradient-descent module GDM (a degradation prompt mixed from
de_dim learned maps by the softmax of the CLIP degradation vector, a cross attention as Phi and a channel attention as
Phi^T) followed by the Restormer blocks as the proximal step."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .restormer import Attention, channel_attention, num_Transformer_Block


class CrossAttention(nn.Module):
    """q, v from the feature map, k from the degradation prompt."""

    def __init__(self, dim, num_heads, bias, promptdim):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qv = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.qv_dwconv = nn.Conv2d(dim * 2, dim * 2, 3, 1, 1, groups=dim * 2, bias=bias)
        self.k = nn.Conv2d(promptdim, dim, 1, bias=bias)
        self.k_dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x, de):
        q, v = self.qv_dwconv(self.qv(x)).chunk(2, dim=1)
        k = self.k_dwconv(self.k(de))
        return self.project_out(channel_attention(q, k, v, self.num_heads, self.temperature))


class GDM(nn.Module):
    def __init__(self, de_dim, dim, stage, degradation_dim=512):
        super().__init__()
        promptdim = int(dim // 10 * stage)
        self.phi = CrossAttention(dim, 2, False, promptdim)
        self.phit = Attention(dim, 2, False)
        self.r = nn.Parameter(torch.ones(1))
        self.linear = nn.Linear(degradation_dim, de_dim)
        self.de_dim = de_dim
        self.prompt_param = nn.Parameter(torch.empty(1, de_dim, promptdim, int(96 // stage), int(96 // stage)))

    def forward(self, x, img, degradation_vector):
        b, _, h, w = x.shape
        de = F.softmax(self.linear(degradation_vector), dim=1).view(b, self.de_dim, 1, 1, 1)
        prompt = torch.sum(de * self.prompt_param.repeat(b, 1, 1, 1, 1), dim=1)
        prompt = F.interpolate(prompt, (h, w), mode="bilinear")
        return x - self.r * self.phit(self.phi(x, prompt) - img)


class DUN_BaseBlock(nn.Module):
    def __init__(self, de_dim, stage, num_blocks, dim, num_heads, ffn_expansion_factor):
        super().__init__()
        self.gradient_descent = GDM(de_dim, dim, stage)
        self.denoiser = num_Transformer_Block(num_blocks, dim, num_heads, ffn_expansion_factor)

    def forward(self, x, img, degradation_vector):
        return self.denoiser(self.gradient_descent(x, img, degradation_vector)), img
