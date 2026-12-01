"""The X-Restormer transformer block (the authors' xrestormer_arch.py): WithBias / BiasFree LayerNorm over channels,
the gated-dconv feed-forward (GDFN), the transposed channel attention (MDTA) and the overlapping cross-attention (OCAB)
with its relative position embedding. The einops rearranges are written as the reshapes and permutes they stand for."""
import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F


def rel_to_abs(x):
    b, l, m = x.shape
    r = (m + 1) // 2
    x = torch.cat((x, torch.zeros((b, l, 1), device=x.device, dtype=x.dtype)), dim=2)
    flat = x.reshape(b, l * (m + 1))
    flat = torch.cat((flat, torch.zeros((b, m - l), device=x.device, dtype=x.dtype)), dim=1)
    return flat.reshape(b, l + 1, m)[:, :l, -r:]


def relative_logits_1d(q, rel_k):
    b, h, w, _ = q.shape
    r = (rel_k.shape[0] + 1) // 2
    logits = torch.einsum("bxyd,rd->bxyr", q, rel_k)
    logits = rel_to_abs(logits.reshape(b * h, w, -1))
    logits = logits.reshape(b, h, w, r)
    return logits.unsqueeze(2).expand(-1, -1, r, -1, -1)          # b x i y j


class RelPosEmb(nn.Module):
    def __init__(self, block_size, rel_size, dim_head):
        super().__init__()
        self.block_size = block_size
        self.rel_height = nn.Parameter(torch.empty(rel_size * 2 - 1, dim_head))
        self.rel_width = nn.Parameter(torch.empty(rel_size * 2 - 1, dim_head))

    def forward(self, q):
        blk = self.block_size
        b, n, d = q.shape
        q = q.reshape(b, blk, n // blk, d)
        lw = relative_logits_1d(q, self.rel_width)                  # b x i y j -> b (x y) (i j)
        b_, x, i, y, j = lw.shape
        lw = lw.permute(0, 1, 3, 2, 4).reshape(b_, x * y, i * j)
        q = q.permute(0, 2, 1, 3)
        lh = relative_logits_1d(q, self.rel_height)                 # b x i y j -> b (y x) (j i)
        b_, x, i, y, j = lh.shape
        lh = lh.permute(0, 3, 1, 4, 2).reshape(b_, y * x, j * i)
        return lw + lh


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super().__init__()
        self.body = BiasFree_LayerNorm(dim) if LayerNorm_type == "BiasFree" else WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return y.reshape(b, h, w, c).permute(0, 3, 1, 2)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hid = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hid * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hid * 2, hid * 2, kernel_size=3, stride=1, padding=1, groups=hid * 2, bias=bias)
        self.project_out = nn.Conv2d(hid, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class ChannelAttention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q, k, v = (t.reshape(b, self.num_heads, c // self.num_heads, h * w) for t in (q, k, v))
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project_out((attn @ v).reshape(b, c, h, w))


class OCAB(nn.Module):
    """Overlapping cross-attention: queries in window_size windows, keys and values in the overlapping windows of
    window_size * (1 + overlap_ratio) around them (nn.Unfold), plus the relative position logits."""

    def __init__(self, dim, window_size, overlap_ratio, num_heads, dim_head, bias):
        super().__init__()
        self.num_spatial_heads = num_heads
        self.dim = dim
        self.window_size = window_size
        self.overlap_win_size = int(window_size * overlap_ratio) + window_size
        self.dim_head = dim_head
        self.inner_dim = dim_head * num_heads
        self.scale = dim_head ** -0.5
        self.unfold = nn.Unfold(kernel_size=(self.overlap_win_size, self.overlap_win_size), stride=window_size,
                                padding=(self.overlap_win_size - window_size) // 2)
        self.qkv = nn.Conv2d(dim, self.inner_dim * 3, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(self.inner_dim, dim, kernel_size=1, bias=bias)
        self.rel_pos_emb = RelPosEmb(window_size, self.overlap_win_size, dim_head)

    def forward(self, x):
        b, c, h, w = x.shape
        p, hd, ci = self.window_size, self.num_spatial_heads, self.inner_dim
        nh, nw = h // p, w // p
        qs, ks, vs = self.qkv(x).chunk(3, dim=1)
        qs = qs.reshape(b, ci, nh, p, nw, p).permute(0, 2, 4, 3, 5, 1).reshape(b * nh * nw, p * p, ci)

        def kv(t):
            t = self.unfold(t)
            i = t.shape[-1]
            return t.reshape(b, ci, -1, i).permute(0, 3, 2, 1).reshape(b * i, -1, ci)

        ks, vs = kv(ks), kv(vs)

        def heads(t):
            B, n, _ = t.shape
            return t.reshape(B, n, hd, ci // hd).permute(0, 2, 1, 3).reshape(B * hd, n, ci // hd)

        qs, ks, vs = heads(qs), heads(ks), heads(vs)
        qs = qs * self.scale
        attn = qs @ ks.transpose(-2, -1)
        attn += self.rel_pos_emb(qs)
        out = attn.softmax(dim=-1) @ vs
        d = out.shape[-1]
        out = out.reshape(b, nh, nw, hd, p, p, d).permute(0, 3, 6, 1, 4, 2, 5).reshape(b, hd * d, nh * p, nw * p)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, window_size, overlap_ratio, num_channel_heads, num_spatial_heads, spatial_dim_head,
                 ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.spatial_attn = OCAB(dim, window_size, overlap_ratio, num_spatial_heads, spatial_dim_head, bias)
        self.channel_attn = ChannelAttention(dim, num_channel_heads, bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.norm3 = LayerNorm(dim, LayerNorm_type)
        self.norm4 = LayerNorm(dim, LayerNorm_type)
        self.channel_ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.spatial_ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.channel_attn(self.norm1(x))
        x = x + self.channel_ffn(self.norm2(x))
        x = x + self.spatial_attn(self.norm3(x))
        x = x + self.spatial_ffn(self.norm4(x))
        return x
