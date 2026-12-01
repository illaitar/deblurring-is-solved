"""Spatial parts of VDTR (the authors' model/local_transformer.py): space-to-depth / depth-to-space convs, the FFN and
the windowed (4x4 tokens, optionally shifted) attention layer. einops rearranges are written as view / permute."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpaceToDepth(nn.Module):
    """einops "b c (h p1) (w p2) -> b (p1 p2 c) h w"."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        b, c, H, W = x.shape
        p = self.p
        return x.view(b, c, H // p, p, W // p, p).permute(0, 3, 5, 1, 2, 4).reshape(b, p * p * c, H // p, W // p)


class DepthToSpace(nn.Module):
    """einops "b (p1 p2 c) h w -> b c (h p1) (w p2)"."""

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        b, C, h, w = x.shape
        p = self.p
        c = C // (p * p)
        return x.view(b, p, p, c, h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, c, h * p, w * p)


class Downsample(nn.Module):
    def __init__(self, in_channels, inner_channels, times=2):
        super().__init__()
        self.downsample = nn.Sequential(SpaceToDepth(times), nn.Conv2d(in_channels * times * times, inner_channels, 1))

    def forward(self, x):
        return self.downsample(x)


class Upsample(nn.Module):
    def __init__(self, in_channels, inner_channels, up_times):
        super().__init__()
        self.upsample = nn.Sequential(nn.Conv2d(in_channels, inner_channels * up_times * up_times, 1),
                                      DepthToSpace(up_times))

    def forward(self, x):
        return self.upsample(x)


class FFN(nn.Module):
    def __init__(self, in_channels, inner_channels=None, dropout=0.0):
        super().__init__()
        inner_channels = in_channels if inner_channels is None else inner_channels
        self.ffn = nn.Sequential(nn.Linear(in_channels, inner_channels), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(inner_channels, in_channels), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return self.ffn(x)


def to_patches(x, p):
    """(b, c, H, W) -> (p*p, b*hp*wp, c): einops "b c (hp p1) (wp p2) -> (p1 p2) (b hp wp) c"."""
    b, c, H, W = x.shape
    return x.view(b, c, H // p, p, W // p, p).permute(3, 5, 0, 2, 4, 1).reshape(p * p, b * (H // p) * (W // p), c)


def from_patches(x, p, b, H, W):
    """inverse of to_patches: "(p1 p2) (b hp wp) c -> b c (hp p1) (wp p2)"."""
    c = x.shape[-1]
    return x.reshape(p, p, b, H // p, W // p, c).permute(2, 5, 3, 0, 4, 1).reshape(b, c, H, W)


class LocalAttnLayer(nn.Module):
    """Self-attention inside non-overlapping p x p windows (rolled by shift_size first, no mask, as the authors run it),
    learnable 2-D position embedding, pre-norm, FFN x4."""

    def __init__(self, embedding_dim, patch_size=4, num_heads=3, dropout=0.0, shift_size=0):
        super().__init__()
        self.embedding = embedding_dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = FFN(embedding_dim, embedding_dim * 4, dropout)
        self.shift_size = shift_size
        self.row_embed = nn.Parameter(torch.empty(patch_size, embedding_dim // 2))
        self.col_embed = nn.Parameter(torch.empty(patch_size, embedding_dim // 2))

    def get_learnable_pos(self):
        p = self.patch_size
        return torch.cat([self.row_embed.unsqueeze(1).repeat(1, p, 1), self.col_embed.unsqueeze(0).repeat(p, 1, 1)],
                         dim=-1).flatten(0, 1).unsqueeze(1)

    def forward(self, x):
        B, C, H, W = x.shape
        p, s = self.patch_size, self.shift_size
        if s > 0:
            x = torch.roll(x, shifts=(s, s), dims=(2, 3))
        ph, pw = (p - H % p) % p, (p - W % p) % p
        x = F.pad(x, (0, pw, 0, ph))
        hp, wp = x.shape[-2:]
        xp = to_patches(x, p) + self.get_learnable_pos()
        residual = xp
        xn = self.norm1(xp)
        x = self.attn(query=xn, key=xn, value=xn)[0] + residual
        x = x + self.ffn(self.norm2(x))
        x = from_patches(x, p, B, hp, wp)
        if ph > 0 or pw > 0:
            x = x[..., :H, :W]
        if s > 0:
            x = torch.roll(x, shifts=(-s, -s), dims=(2, 3))
        return x
