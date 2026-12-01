"""Multi-head attention over token sequences, the transformer MLP and PEG (as models/Stripformer.py of the authors)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Scaled dot-product attention with head_num heads: (q, k, v) [N, L, C] -> [N, L, C]."""

    def __init__(self, head_num):
        super().__init__()
        self.num_attention_heads = head_num
        self.softmax = nn.Softmax(dim=-1)

    def _heads(self, x):
        n, l, c = x.size()
        return x.view(n, l, self.num_attention_heads, c // self.num_attention_heads).permute(0, 2, 1, 3).contiguous()

    def forward(self, q, k, v):
        n, l, c = q.size()
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        s = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(q.size(-1))
        o = torch.matmul(self.softmax(s), v)
        return o.permute(0, 2, 1, 3).contiguous().view(n, l, c)


class Mlp(nn.Module):
    """fc1 (4x) -> GELU -> fc2."""

    def __init__(self, hidden_size):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, 4 * hidden_size)
        self.fc2 = nn.Linear(4 * hidden_size, hidden_size)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class PEG(nn.Module):
    """Conditional positional embedding: x + depthwise 3x3 conv(x)."""

    def __init__(self, hidden_size):
        super().__init__()
        self.PEG = nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1, groups=hidden_size)

    def forward(self, x):
        return self.PEG(x) + x


def channel_norm(norm, x):
    """LayerNorm over the channels of [B, C, H, W] (the same view/permute round trip as the authors)."""
    b, c, h, w = x.shape
    return norm(x.view(b, c, h * w).permute(0, 2, 1).contiguous()).permute(0, 2, 1).contiguous().view(b, c, h, w)


def ffn_peg(blk, attn_out, h):
    """The common tail of both strip blocks: residual, LayerNorm + MLP residual over the tokens, then PEG."""
    b, c, hh, ww = h.shape
    x = (attn_out + h).view(b, c, hh * ww).permute(0, 2, 1).contiguous()
    x = blk.ffn(blk.ffn_norm(x)) + x
    return blk.PEG(x.permute(0, 2, 1).contiguous().view(b, c, hh, ww))
