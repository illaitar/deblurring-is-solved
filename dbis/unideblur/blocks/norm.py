"""Channel LayerNorms of UniDeblur on [B, C, H, W]: mean and variance over the channels of every pixel, scale and
bias. The authors go through b (h w) c with einops; the same permute / reshape here, so the output is the same
channels-last view. eps 1e-6 in util_basicblock.LayerNorm (EVSBlock, the kernel branch's first block), 1e-5 in
BioIR's (BioBlock)."""
import torch
import torch.nn as nn


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + self.eps) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.body = WithBias_LayerNorm(dim, eps)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return y.reshape(b, h, w, c).permute(0, 3, 1, 2)
