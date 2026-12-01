"""Temporal fusion of VDTR (the authors' model/temporal_transformer.py): attention over the n frames' p x p windows
(n*p*p tokens), the second layer shifted by p/2, the last one querying the centre frame only."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .local_transformer import FFN


class TemporalTransformer(nn.Module):
    def __init__(self, embedding_dim=128, num_frames=5, patch_size=4, num_heads=3, dropout=0.0, shift_size=0):
        super().__init__()
        self.embedding = embedding_dim
        self.num_frames = num_frames
        self.patch_size = patch_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.attn = nn.MultiheadAttention(embedding_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.ffn = FFN(embedding_dim, embedding_dim * 4, dropout)
        self.row_embed = nn.Parameter(torch.empty(patch_size, embedding_dim // 3))
        self.col_embed = nn.Parameter(torch.empty(patch_size, embedding_dim // 3))
        self.depth_embed = nn.Parameter(torch.empty(num_frames, embedding_dim - embedding_dim // 3 * 2))

    def get_learnable_pos(self):
        n, p = self.num_frames, self.patch_size
        return torch.cat([self.row_embed.unsqueeze(0).unsqueeze(2).repeat(n, 1, p, 1),
                          self.col_embed.unsqueeze(0).unsqueeze(0).repeat(n, p, 1, 1),
                          self.depth_embed.unsqueeze(1).unsqueeze(1).repeat(1, p, p, 1)], dim=-1).flatten(0, 2).unsqueeze(1)

    def forward(self, x, ref_idx=None):
        b, n, c, h, w = x.shape
        p, s = self.patch_size, self.shift_size
        if s > 0:
            x = torch.roll(x, shifts=(s, s), dims=(3, 4))
        ph, pw = (p - h % p) % p, (p - w % p) % p
        x = F.pad(x, (0, pw, 0, ph))
        H, W = x.shape[-2:]
        hp, wp = H // p, W // p
        # "b n c (hp p1) (wp p2) -> (n p1 p2) (b hp wp) c"
        xp = x.reshape(b, n, c, hp, p, wp, p).permute(1, 4, 6, 0, 3, 5, 2).reshape(n * p * p, b * hp * wp, c)
        sl = slice(ref_idx * p * p, (ref_idx + 1) * p * p) if ref_idx is not None else slice(None)
        residual = xp[sl]
        xn = self.norm1(xp) + self.get_learnable_pos()
        x = self.attn(query=xn[sl], key=xn, value=xn)[0] + residual
        x = x + self.ffn(self.norm2(x))
        if ref_idx is None:   # "(n p1 p2) (b hp wp) c -> b n c (hp p1) (wp p2)"
            x = x.reshape(n, p, p, b, hp, wp, c).permute(3, 0, 6, 4, 1, 5, 2).reshape(b, n, c, H, W)
        else:                 # "(p1 p2) (b hp wp) c -> b c (hp p1) (wp p2)"
            x = x.reshape(p, p, b, hp, wp, c).permute(2, 5, 3, 0, 4, 1).reshape(b, c, H, W)
        if ph > 0 or pw > 0:
            x = x[..., :h, :w]
        if s > 0:
            x = torch.roll(x, shifts=(-s, -s), dims=(-2, -1))
        return x


class TemporalFusion(nn.Module):
    def __init__(self, embedding_dim=96, num_frames=5, patch_size=4, num_heads=3, dropout=0.0, two_layer=True):
        super().__init__()
        self.two_layer = two_layer
        self.temp_transformer = TemporalTransformer(embedding_dim, num_frames, patch_size, num_heads, dropout, 0)
        if two_layer:
            self.temp_transformer2 = TemporalTransformer(embedding_dim, num_frames, patch_size, num_heads, dropout,
                                                         patch_size // 2)

    def forward(self, x):
        n = x.shape[1]
        if self.two_layer:
            x = self.temp_transformer2(x)
        return self.temp_transformer(x, ref_idx=n // 2)
