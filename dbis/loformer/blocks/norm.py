"""Channel LayerNorm with bias (the authors' norm_util.LayerNorm / WithBias_LayerNorm, eps 1e-5 inside the sqrt; the
UniMotionDeblur release, LoFormer_arch.py of the DeepRFTv3 fork, defines its own with eps 1e-6)."""
import torch
import torch.nn as nn


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))
        self.bias = nn.Parameter(torch.empty(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + self.eps) * self.weight + self.bias


class LayerNorm(nn.Module):
    """[B, C, H, W] -> normalised over C (computed on the [B, HW, C] view, as the authors do)."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.body = WithBias_LayerNorm(dim, eps)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return y.reshape(b, h, w, c).permute(0, 3, 1, 2)
