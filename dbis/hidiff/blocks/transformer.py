"""The restoration network's blocks (hi_diff/archs/Transformer_arch.py, built on Restormer): MDTA attention and GDFN
feed-forward modulated by the prior at group 1, the Hierarchical Integration Module (cross-attention from pixels to the
prior tokens) at group > 1, the resizing convs. Weight names as the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WithBias_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


def _ln(dim, kind):
    return BiasFree_LayerNorm(dim) if kind == "BiasFree" else WithBias_LayerNorm(dim)


class LayerNorm(nn.Module):
    """Over channels of a [B, C, H, W] map."""
    def __init__(self, dim, kind):
        super().__init__()
        self.body = _ln(dim, kind)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.flatten(2).transpose(1, 2))
        return y.transpose(1, 2).reshape(b, c, h, w)


class LayerNorm_Without_Shape(nn.Module):
    def __init__(self, dim, kind):
        super().__init__()
        self.body = _ln(dim, kind)

    def forward(self, x):
        return self.body(x)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, embed_dim, group):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)
        if group == 1:
            self.ln1 = nn.Linear(embed_dim * 4, dim)
            self.ln2 = nn.Linear(embed_dim * 4, dim)

    def forward(self, x, prior=None):
        if prior is not None:
            x = x * self.ln1(prior)[..., None, None] + self.ln2(prior)[..., None, None]
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias, embed_dim, group):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, 1, 1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        if group == 1:
            self.ln1 = nn.Linear(embed_dim * 4, dim)
            self.ln2 = nn.Linear(embed_dim * 4, dim)

    def forward(self, x, prior=None):
        b, c, h, w = x.shape
        if prior is not None:
            x = x * self.ln1(prior)[..., None, None] + self.ln2(prior)[..., None, None]
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.num_heads, c // self.num_heads, h * w) for t in (q, k, v))
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project_out((attn @ v).reshape(b, c, h, w))


class HIM(nn.Module):
    """Hierarchical Integration Module: pixels (queries) attend to the prior tokens (keys, values), residual add."""
    def __init__(self, dim, num_heads, bias, embed_dim, LayerNorm_type, qk_scale=None):
        super().__init__()
        self.num_heads = num_heads
        self.scale = qk_scale or (dim // num_heads) ** -0.5
        self.norm1 = LayerNorm_Without_Shape(dim, LayerNorm_type)
        self.norm2 = LayerNorm_Without_Shape(embed_dim * 4, LayerNorm_type)
        self.q = nn.Linear(dim, dim, bias=bias)
        self.kv = nn.Linear(embed_dim * 4, 2 * dim, bias=bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, prior):
        B, C, H, W = x.shape
        nh = self.num_heads
        x = x.flatten(2).transpose(1, 2)                              # b (h w) c
        q = self.q(self.norm1(x))
        k, v = self.kv(self.norm2(prior)).chunk(2, dim=-1)
        q, k, v = (t.reshape(B, t.shape[1], nh, C // nh).transpose(1, 2) for t in (q, k, v))
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        out = self.proj((attn @ v).transpose(1, 2).reshape(B, H * W, C))
        x = x + out
        return x.transpose(1, 2).reshape(B, C, H, W).contiguous()


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, embed_dim, group):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias, embed_dim, group)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias, embed_dim, group)

    def forward(self, x, prior=None):
        x = x + self.attn(self.norm1(x), prior)
        return x + self.ffn(self.norm2(x), prior)


class BasicLayer(nn.Module):
    """HIM with the prior tokens (group > 1), or prior modulation inside every block (group 1, one token)."""
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, embed_dim, num_blocks, group):
        super().__init__()
        self.group = group
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type,
                                                      embed_dim, group) for _ in range(num_blocks)])
        if group > 1:
            self.him = HIM(dim, num_heads, bias, embed_dim, LayerNorm_type)

    def forward(self, x, prior=None):
        if prior is not None and self.group > 1:
            x = self.him(x, prior)
            prior = None
        for blk in self.blocks:
            x = blk(x, prior)
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, 1, 1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class TokenMix(nn.Module):
    """Rearrange('b n c -> b c n'), Linear over tokens, Rearrange back, Linear over channels (down_1, down_2)."""
    def __init__(self, n_in, n_out, c):
        super().__init__()
        self.tok = nn.Linear(n_in, n_out)
        self.ch = nn.Linear(c, c)

    def forward(self, p):
        return self.ch(self.tok(p.transpose(1, 2)).transpose(1, 2))
