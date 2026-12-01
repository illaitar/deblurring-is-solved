"""The Stoformer block: window attention whose window grid is shifted stochastically in training and, at test time,
averaged over all win_size**2 shifts (the authors' eval expectation), followed by LeFF. Token maps are [B, H*W, C];
H and W are passed explicitly (the authors' code assumed square inputs, H = W = sqrt(L))."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fasttri
from .fastattn import sto_attention

_TRITON = os.environ.get("DBISF_STO_TORCH") != "1"     # tests: 1 = the plain PyTorch one-pass path


def window_partition(x, win):
    B, H, W, C = x.shape
    x = x.view(B, H // win, win, W // win, win, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)


def window_reverse(windows, win, H, W):
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class LeFF(nn.Module):
    """Linear -> GELU -> depthwise 3x3 conv -> GELU -> linear."""

    def __init__(self, dim=32, hidden_dim=128):
        super().__init__()
        self.linear1 = nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU())
        self.dwconv = nn.Sequential(nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim), nn.GELU())
        self.linear2 = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(self, x, H, W):
        B, L, _ = x.shape
        x = self.linear1(x)
        x = x.view(B, H, W, -1).permute(0, 3, 1, 2)            # b (h w) c -> b c h w
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)                         # b c h w -> b (h w) c
        return self.linear2(x)


def _shift_mask(H, W, win, ho, wo, like):
    m = torch.zeros((1, H, W, 1)).type_as(like)
    hs = (slice(0, -win), slice(-win, -ho), slice(-ho, None)) if ho > 0 else (slice(0, None),)
    ws = (slice(0, -win), slice(-win, -wo), slice(-wo, None)) if wo > 0 else (slice(0, None),)
    cnt = 0
    for h in hs:
        for w in ws:
            m[:, h, w, :] = cnt
            cnt += 1
    m = window_partition(m, win).view(-1, win * win)
    a = m.unsqueeze(1) - m.unsqueeze(2)
    return a.masked_fill(a != 0, float(-100.0)).masked_fill(a == 0, float(0.0))


class StoTransformerBlock(nn.Module):
    fast = False                              # dbisf: set by Stoformer(fast=True)
    exact = False                             # dbisf: a softmax per window (set for the 1/16 bottleneck)

    def __init__(self, dim, num_heads, win_size=8, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.dim, self.num_heads, self.win_size = dim, num_heads, win_size
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.empty((2 * win_size - 1) ** 2, num_heads))
        c = torch.arange(win_size)
        coords = torch.stack(torch.meshgrid([c, c], indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += win_size - 1
        rel[:, :, 1] += win_size - 1
        rel[:, :, 0] *= 2 * win_size - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.norm1 = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.softmax = nn.Softmax(dim=-1)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = LeFF(dim, int(dim * mlp_ratio))

    def attention(self, q, k, v, attn_mask):
        B_, h, N_, C_ = q.shape
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        n = self.win_size * self.win_size
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        nW = attn_mask.shape[0]
        attn = attn.view(B_ // nW, nW, self.num_heads, N_, N_) + attn_mask.unsqueeze(1).unsqueeze(0)
        attn = self.softmax(attn.view(-1, self.num_heads, N_, N_))
        return self.proj((attn @ v).transpose(1, 2).reshape(B_, N_, h * C_))

    def _shifted(self, q, kv, ho, wo, H, W, C, like):
        win = self.win_size
        mask = _shift_mask(H, W, win, ho, wo, like)
        sq = torch.roll(q, shifts=(-ho, -wo), dims=(1, 2))
        skv = torch.roll(kv, shifts=(-ho, -wo), dims=(1, 2))
        qw = window_partition(sq, win).view(-1, win * win, C)
        B_, N_, C_ = qw.shape
        qw = qw.reshape(B_, N_, self.num_heads, C_ // self.num_heads).permute(0, 2, 1, 3)
        kvw = window_partition(skv, win).view(-1, win * win, 2 * C)
        kvw = kvw.reshape(B_, N_, 2, self.num_heads, C_ // self.num_heads).permute(2, 0, 3, 1, 4)
        y = self.attention(qw, kvw[0], kvw[1], mask).view(-1, win, win, C)
        return torch.roll(window_reverse(y, win, H, W), shifts=(ho, wo), dims=(1, 2))

    def forward(self, x, H, W):
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        q = self.to_q(x).view(B, H, W, C)
        kv = self.to_kv(x).view(B, H, W, 2 * C)
        if self.fast and not self.training:   # dbisf: the same mean over all shifts in one pass (fastattn.py)
            k, v = kv.split(C, -1)
            if not self.exact and _TRITON and fasttri.available(q):
                a = fasttri.sto_attention_tri(q * self.scale, k, v, self.relative_position_bias_table, self.win_size,
                                              self.num_heads)
            else:
                a = sto_attention(q * self.scale, k, v, self.relative_position_bias_table, self.win_size,
                                  self.num_heads, self.exact)
            x = self.proj(a)
        elif self.training:                   # one random shift of the window grid (the authors' training)
            ho = int(torch.randint(self.win_size, ()).item())
            wo = int(torch.randint(self.win_size, ()).item())
            x = self._shifted(q, kv, ho, wo, H, W, C, x).view(B, H * W, C)
        else:                                 # running mean over all win_size**2 shifts, as the authors compute it
            avg = torch.zeros((B, H * W, C), device=x.device)
            num = 0
            for ho in range(self.win_size):
                for wo in range(self.win_size):
                    y = self._shifted(q, kv, ho, wo, H, W, C, x).view(B, H * W, C)
                    avg = num / (num + 1) * avg + y / (num + 1)
                    num += 1
            x = avg
        x = shortcut + x
        return x + self.mlp(self.norm2(x), H, W)


class BasicStoformerLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, win_size, mlp_ratio=4.0, qkv_bias=True):
        super().__init__()
        self.blocks = nn.ModuleList([StoTransformerBlock(dim, num_heads, win_size, mlp_ratio, qkv_bias)
                                     for _ in range(depth)])

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        return x
