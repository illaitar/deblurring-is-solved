"""DeblurDiNAT blocks (models/DeblurDiNATL.py): LayerNorm (with bias, over channels), GDFN, DMFN, LGFF and TransBlock
(dilated neighborhood attention with channel modulation, then DMFN)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .neighborhood import NeighborhoodAttention2D


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):                      # [B, N, C]
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / (sigma + 1e-5).sqrt() * self.weight + self.bias



class LayerNorm(nn.Module):
    """[B, C, H, W] normalised over C (the authors' to_3d / to_4d round trip)."""

    def __init__(self, dim):
        super().__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        if getattr(self, "fast", False):                   # dbisf: F.layer_norm over C (same statistics, float32)
            y = F.layer_norm(x.permute(0, 2, 3, 1).float(), (c,), self.body.weight, self.body.bias, 1e-5)
            return y.to(x.dtype).permute(0, 3, 1, 2)
        y = self.body(x.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(b, c, h, w)


class GDFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hid = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class DMFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hid = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hid * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, 3, padding=1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(x1 * x2)

    def forward_bhwc(self, x):
        """dbisf: x [B, H, W, C]; the 1x1 convs as linear layers, the depthwise conv on the channels_last view."""
        h = F.linear(x, self.project_in.weight.flatten(1), self.project_in.bias)
        h = self.dwconv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x1, x2 = h.chunk(2, dim=-1)
        return F.linear(x1 * x2, self.project_out.weight.flatten(1), self.project_out.bias)


class LGFF(nn.Module):
    """Lightweight gated feature fusion."""

    def __init__(self, in_dim, out_dim, ffn_expansion_factor, bias):
        super().__init__()
        self.project_in = nn.Sequential(nn.Conv2d(in_dim, in_dim, 3, padding=1, groups=in_dim),
                                        nn.Conv2d(in_dim, out_dim, 1))
        self.norm = LayerNorm(out_dim)
        self.ffn = GDFN(out_dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = self.project_in(x)
        return x + self.ffn(self.norm(x))


class TransBlock(nn.Module):
    def __init__(self, dim, num_heads, kernel, dilation, ffn_expansion_factor, bias):
        super().__init__()
        self.na2d = NeighborhoodAttention2D(dim, num_heads, kernel, dilation)
        self.norm1 = LayerNorm(dim)
        self.conv = nn.Conv1d(1, 1, 3, padding=1, bias=False)
        self.norm2 = LayerNorm(dim)
        self.ffn = DMFN(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        n = self.norm1(x)
        a = self.na2d(n.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        s = n.mean((2, 3), keepdim=True)                                   # AdaptiveAvgPool2d(1)
        s = self.conv(s.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1).sigmoid()
        x = x + a * s.expand_as(n)
        return x + self.ffn(self.norm2(x))

    def forward_bhwc(self, x):
        """dbisf: the same block on x [B, H, W, C] (no layout changes inside; Decoder.forward_fast permutes once per
        stage)."""
        C = x.shape[-1]
        n = F.layer_norm(x.float(), (C,), self.norm1.body.weight, self.norm1.body.bias, 1e-5).to(x.dtype)
        a = self.na2d(n)
        s = F.conv1d(n.float().mean((1, 2))[:, None, :], self.conv.weight.float(), padding=1).sigmoid()
        x = x + a * s[:, 0, None, None, :].to(a.dtype)
        n = F.layer_norm(x.float(), (C,), self.norm2.body.weight, self.norm2.body.bias, 1e-5).to(x.dtype)
        return x + self.ffn.forward_bhwc(n)
