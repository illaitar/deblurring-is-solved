"""Neighborhood attention 2D (NATTEN 0.14.6 natten/natten2d.py NeighborhoodAttention2D) in plain PyTorch: same
parameters (qkv, rpb, proj), the same window-start rules (csrc/cpu/natten_cpu_commons.h get_window_start, with
dilation), the same relative position bias index, zero padding when the map is smaller than kernel x dilation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def na_index(L, K, d, device):
    """Key indices (L, K) along one axis and the rpb index (L, K) = (key - query) / d + K - 1."""
    ns = K // 2
    i = torch.arange(L)
    if d <= 1:
        start = (i - ns).clamp(min=0) + (i + ns >= L).long() * (L - i - ns - 1)
    else:
        imodd = i % d
        a = (L // d) * d
        b = L - a
        hi = torch.where(imodd < b, L - b + imodd - 2 * ns * d, a + imodd - K * d)
        start = i - ns * d
        start = torch.where(start < 0, imodd, torch.where(i + ns * d >= L, hi, start))
    keys = start[:, None] + torch.arange(K)[None] * d
    return keys.to(device), ((keys - i[:, None]) // d + K - 1).to(device)


def na2d(q, k, v, rpb, K, d):
    """natten2dqkrpb + softmax + natten2dav on (B, heads, H, W, hd); q already scaled."""
    B, h, H, W, hd = q.shape
    ky, by = na_index(H, K, d, q.device)
    kx, bx = na_index(W, K, d, q.device)
    logits = q.new_empty(B, h, H, W, K * K)
    for a in range(K):
        ka = k.index_select(2, ky[:, a])
        for b in range(K):
            logits[..., a * K + b] = (q * ka.index_select(3, kx[:, b])).sum(-1)
    if rpb is not None:
        logits += rpb[:, by[:, None, :, None], bx[None, :, None, :]].reshape(h, H, W, K * K).to(logits.dtype)
    attn = logits.softmax(-1)
    out = torch.zeros_like(q)
    for a in range(K):
        va = v.index_select(2, ky[:, a])
        for b in range(K):
            out += attn[..., a * K + b, None] * va.index_select(3, kx[:, b])
    return out


class NeighborhoodAttention2D(nn.Module):
    """x [B, H, W, C] -> [B, H, W, C]."""

    def __init__(self, dim, num_heads, kernel_size, dilation=1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.kernel_size = kernel_size
        self.dilation = dilation or 1
        self.window_size = kernel_size * self.dilation
        self.qkv = nn.Linear(dim, dim * 3)
        self.rpb = nn.Parameter(torch.zeros(num_heads, 2 * kernel_size - 1, 2 * kernel_size - 1))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, Hp, Wp, C = x.shape
        pad_r = max(0, self.window_size - Wp)
        pad_b = max(0, self.window_size - Hp)
        if pad_r or pad_b:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, H, W, _ = x.shape
        if getattr(self, "fast", False):                   # dbisf: one gather per pass (fastna.py)
            from .fastna import na2d_flat, na2d_fused
            if self.fast == "triton" and x.is_cuda:
                qkv = self.qkv(x).reshape(B, H * W, 3 * C)
                x = na2d_fused(qkv, self.rpb, self.kernel_size, self.dilation, H, W, self.num_heads,
                               self.scale).reshape(B, H, W, C)
            else:
                qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                o = na2d_flat(qkv[0] * self.scale, qkv[1], qkv[2], self.rpb, self.kernel_size, self.dilation, H, W,
                              getattr(self, "chunk", None))
                x = o.to(qkv.dtype).transpose(1, 2).reshape(B, H, W, C)
            if pad_r or pad_b:
                x = x[:, :Hp, :Wp, :]
            return self.proj(x)
        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, self.head_dim).permute(3, 0, 4, 1, 2, 5)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        x = na2d(q, k, v, self.rpb, self.kernel_size, self.dilation)
        x = x.permute(0, 2, 3, 1, 4).reshape(B, H, W, C)
        if pad_r or pad_b:
            x = x[:, :Hp, :Wp, :]
        return self.proj(x)
