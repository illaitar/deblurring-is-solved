"""The temporal block of DSTNet at 1/4 of the frame (CWGDN of basicsr/archs/ChanDynamic_GMLP.py): a channel LayerNorm
and a gated feed-forward network whose 3-frame temporal convs (Conv3d (3, 1, 1)) mix neighbouring frames and whose
gate goes through the channel-wise dynamic conv."""
import torch
import torch.nn as nn

from .dynconv import DynamicDWConv


class WithBias_LayerNorm(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    """Over the channels of (n, c, h, w), as the authors: (n, h w, c), normalise, back. fast (dbisf): the same formula
    as one F.layer_norm (biased variance, eps 1e-5 inside the root; float32 under autocast)."""
    fast = False

    def __init__(self, c):
        super().__init__()
        self.body = WithBias_LayerNorm(c)

    def forward(self, x):
        n, c, h, w = x.shape
        if self.fast:
            y = torch.nn.functional.layer_norm(x.permute(0, 2, 3, 1), (c,), self.body.weight, self.body.bias, 1e-5)
            return y.permute(0, 3, 1, 2).to(x.dtype)
        y = self.body(x.permute(0, 2, 3, 1).reshape(n, h * w, c))
        return y.reshape(n, h, w, c).permute(0, 3, 1, 2)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=4, bias=False):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv3d(dim, hidden * 2, (3, 1, 1), 1, (1, 0, 0), bias=bias)
        self.project_out = nn.Conv3d(hidden, dim, (3, 1, 1), 1, (1, 0, 0), bias=bias)
        self.kerner_conv_channel = DynamicDWConv(hidden, 3, 1, hidden)      # (the authors' name)

    def forward(self, x):                                   # b c t h w
        x1, x2 = self.project_in(x).chunk(2, dim=1)
        b, c, t, h, w = x1.shape
        x1 = self.kerner_conv_channel(x1.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w))
        x1 = x1.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        return self.project_out(x1 * x2)


class CWGDN(nn.Module):
    """forward(x (b, t, c, h, w)) -> the same shape."""

    def __init__(self, dim, ffn_expansion_factor=4, bias=False):
        super().__init__()
        self.norm2 = LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        b, t, c, h, w = x.shape
        y = self.norm2(x.reshape(b * t, c, h, w)).reshape(b, t, c, h, w)
        y = self.ffn(y.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)
        return y + x
