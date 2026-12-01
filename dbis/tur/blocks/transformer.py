"""The transformer parts of TransWeather (transweather_model.py of the authors): overlapping patch embedding, the
efficient attention with spatial reduction (encoder), the attention with learned task queries (decoder), the Mix-FFN
and the two blocks. Inference only: dropout and drop path are identities and are left out."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def layer_norm(dim):
    return nn.LayerNorm(dim, eps=1e-6)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride, patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)                  # default eps 1e-5, as the authors

    def forward(self, x):
        x = self.proj(x)
        _, _, h, w = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), h, w


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        return self.dwconv(x.transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = DWConv(hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x, h, w):
        return self.fc2(self.act(self.dwconv(self.fc1(x), h, w)))


class Attention(nn.Module):
    """Multi-head attention whose keys and values come from the map reduced by a stride-sr conv."""

    def __init__(self, dim, num_heads, sr_ratio=1):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def queries(self, x):
        b, n, c = x.shape
        return self.q(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.queries(x)
        if self.sr_ratio > 1:
            x = self.norm(self.sr(x.permute(0, 2, 1).reshape(b, c, h, w)).reshape(b, c, -1).permute(0, 2, 1))
        k, v = self.kv(x).reshape(b, -1, 2, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q = self.adapt(q, v)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))

    def adapt(self, q, v):
        return q


class Attention_dec(Attention):
    """The decoder attention: 48 learned task queries, resized (nearest) to the number of keys, as the authors do."""

    def __init__(self, dim, num_heads, sr_ratio=1):
        super().__init__(dim, num_heads, sr_ratio)
        self.task_query = nn.Parameter(torch.empty(1, 48, dim))

    def queries(self, x):
        b, n, c = x.shape
        tq = self.task_query.expand(b, -1, -1)
        return self.q(tq).reshape(b, tq.shape[1], self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

    def adapt(self, q, v):
        return F.interpolate(q, size=(v.shape[2], v.shape[3]))


class Block(nn.Module):
    attention = Attention

    def __init__(self, dim, num_heads, mlp_ratio, sr_ratio):
        super().__init__()
        self.norm1 = layer_norm(dim)
        self.attn = self.attention(dim, num_heads, sr_ratio)
        self.norm2 = layer_norm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, h, w):
        x = x + self.attn(self.norm1(x), h, w)
        return x + self.mlp(self.norm2(x), h, w)


class Block_dec(Block):
    attention = Attention_dec
