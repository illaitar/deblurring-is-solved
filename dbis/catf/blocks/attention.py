"""The attention blocks of CATF (from VDTR): the local window transformer layer and the temporal fusion. The einops
rearranges of the authors are written as the reshapes and permutes they stand for."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import FFN


def to_patches(x, p):
    """b c (hp p1) (wp p2) -> (p1 p2) (b hp wp) c"""
    b, c, h, w = x.shape
    return x.reshape(b, c, h // p, p, w // p, p).permute(3, 5, 0, 2, 4, 1).reshape(p * p, b * (h // p) * (w // p), c)


def from_patches(x, p, b, h, w):
    """(p1 p2) (b hp wp) c -> b c (hp p1) (wp p2)"""
    c = x.shape[-1]
    return x.reshape(p, p, b, h // p, w // p, c).permute(2, 5, 3, 0, 4, 1).reshape(b, c, h, w)


class LocalAttnLayer(nn.Module):
    """Self-attention inside p x p windows (optionally shifted by shift_size), learnable position, FFN."""

    def __init__(self, embedding_dim, patch_size=4, num_heads=3, shift_size=0):
        super().__init__()
        self.embedding, self.patch_size, self.num_heads, self.shift_size = embedding_dim, patch_size, num_heads, shift_size
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads, 0.0)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = FFN(embedding_dim, embedding_dim * 4)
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
        ph, pw = -H % p, -W % p
        x = F.pad(x, (0, pw, 0, ph))
        hp, wp = x.shape[-2:]
        xp = to_patches(x, p) + self.get_learnable_pos()
        residual = xp
        xp = self.norm1(xp)
        x = self.attn(query=xp, key=xp, value=xp)[0] + residual
        x = x + self.ffn(self.norm2(x))
        x = from_patches(x, p, B, hp, wp)
        if ph > 0 or pw > 0:
            x = x[..., :H, :W]
        if s > 0:
            x = torch.roll(x, shifts=(-s, -s), dims=(2, 3))
        return x


class EncoderBlock(nn.Module):
    """A stack of LocalAttnLayer, every second one shifted by patch_size / 2 (down_times 1: no patch embedding)."""

    def __init__(self, inner_channels, patch_size=4, num_layers=12, num_heads=3):
        super().__init__()
        self.attn_layers = nn.Sequential(*[
            LocalAttnLayer(inner_channels, patch_size, num_heads, shift_size=0 if i % 2 == 0 else patch_size // 2)
            for i in range(num_layers)])

    def forward(self, x):
        return self.attn_layers(x)


class TemporalTransformer(nn.Module):
    """Attention over the p x p windows of n frames; the query is the window of frame ref_idx (shift 0 here)."""

    def __init__(self, embedding_dim=128, num_frames=2, patch_size=4, num_heads=3):
        super().__init__()
        self.embedding, self.num_frames, self.patch_size = embedding_dim, num_frames, patch_size
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads, 0.0)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = FFN(embedding_dim, embedding_dim * 4)
        e3 = embedding_dim // 3
        self.row_embed = nn.Parameter(torch.empty(patch_size, e3))
        self.col_embed = nn.Parameter(torch.empty(patch_size, e3))
        self.depth_embed = nn.Parameter(torch.empty(num_frames, embedding_dim - e3 * 2))

    def get_learnable_pos(self):
        n, p = self.num_frames, self.patch_size
        return torch.cat([self.row_embed.unsqueeze(0).unsqueeze(2).repeat(n, 1, p, 1),
                          self.col_embed.unsqueeze(0).unsqueeze(0).repeat(n, p, 1, 1),
                          self.depth_embed.unsqueeze(1).unsqueeze(1).repeat(1, p, p, 1)], dim=-1).flatten(0, 2).unsqueeze(1)

    def forward(self, x, ref_idx=0):
        b, n, c, h, w = x.shape
        p = self.patch_size
        ph, pw = -h % p, -w % p
        x = F.pad(x, (0, pw, 0, ph))
        hp, wp = x.shape[-2:]
        # b n c (hp p1) (wp p2) -> (n p1 p2) (b hp wp) c
        xp = x.reshape(b, n, c, hp // p, p, wp // p, p).permute(1, 4, 6, 0, 3, 5, 2).reshape(n * p * p, -1, c)
        sl = slice(ref_idx * p * p, (ref_idx + 1) * p * p)
        residual = xp[sl]
        xp = self.norm1(xp) + self.get_learnable_pos()
        x = self.attn(query=xp[sl], key=xp, value=xp)[0] + residual
        x = x + self.ffn(self.norm2(x))
        x = from_patches(x, p, b, hp, wp)
        if ph > 0 or pw > 0:
            x = x[..., :h, :w]
        return x


class TemporalFusion(nn.Module):
    """Two 3x3 convs on every frame, then the temporal transformer with frame 0 as the query (two_layer False)."""

    def __init__(self, embedding_dim=256, num_frames=3, patch_size=4, num_heads=8):
        super().__init__()
        self.temp_transformer = TemporalTransformer(embedding_dim, num_frames, patch_size, num_heads)
        self.tempmid = nn.Sequential(nn.Conv2d(embedding_dim, embedding_dim, 3, 1, 1), nn.LeakyReLU(0.1),
                                     nn.Conv2d(embedding_dim, embedding_dim, 3, 1, 1), nn.LeakyReLU(0.1))

    def forward(self, x):
        b, n, c, h, w = x.shape
        x = self.tempmid(x.reshape(-1, c, h, w)).reshape(b, n, c, h, w)
        return self.temp_transformer(x, ref_idx=0)
