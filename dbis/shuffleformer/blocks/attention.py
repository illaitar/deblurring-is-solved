"""Window self-attention of ShuffleFormer (the authors' LinearProjection, WindowAttention, window_partition and
window_reverse; the Uformer code they build on), with the einops repeat written out (its ratio is always 1 here)."""
import torch
import torch.nn as nn


def window_partition(x, win):
    """(B, H, W, C) -> (B * H/win * W/win, win, win, C)."""
    B, H, W, C = x.shape
    x = x.view(B, H // win, win, W // win, win, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, win, win, C)


def window_reverse(windows, win, H, W):
    """The inverse of window_partition."""
    B = int(windows.shape[0] / (H * W / win / win))
    x = windows.view(B, H // win, W // win, win, win, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class LinearProjection(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, bias=True):
        super().__init__()
        inner = dim_head * heads
        self.heads = heads
        self.to_q = nn.Linear(dim, inner, bias=bias)
        self.to_kv = nn.Linear(dim, inner * 2, bias=bias)

    def forward(self, x):
        B_, N, C = x.shape
        q = self.to_q(x).reshape(B_, N, 1, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        kv = self.to_kv(x).reshape(B_, N, 2, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        return q[0], kv[0], kv[1]


class WindowAttention(nn.Module):
    """Multi-head self-attention inside win x win windows with a learned relative position bias."""

    def __init__(self, dim, win_size, num_heads, qkv_bias=True, qk_scale=None):
        super().__init__()
        self.dim, self.win_size, self.num_heads = dim, win_size, num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * win_size[0] - 1) * (2 * win_size[1] - 1), num_heads))
        ch, cw = torch.arange(win_size[0]), torch.arange(win_size[1])
        coords = torch.flatten(torch.stack(torch.meshgrid([ch, cw], indexing="ij")), 1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += win_size[0] - 1
        rel[:, :, 1] += win_size[1] - 1
        rel[:, :, 0] *= 2 * win_size[1] - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv = LinearProjection(dim, num_heads, dim // num_heads, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B_, N, C = x.shape
        q, k, v = self.qkv(x)
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        n = self.win_size[0] * self.win_size[1]
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        attn = self.softmax(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)
