"""GRL's mixed attention (the authors' models/common/mixed_attn_block_efficient.py and the parts of
mixed_attn_block.py it uses): a shared QKV projection split between shifted-window attention and anchored stripe
attention, cosine similarity with a learned logit scale and a continuous relative-position bias (CPB MLP)."""
import math
from math import prod

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import bchw_to_blc, blc_to_bchw, blc_to_bhwc, stripe_info, window_partition, window_reverse


class CPB_MLP(nn.Sequential):
    def __init__(self, in_channels, out_channels, channels=512):
        super().__init__(nn.Linear(in_channels, channels, bias=True), nn.ReLU(inplace=True),
                         nn.Linear(channels, out_channels, bias=False))


class AffineTransform(nn.Module):
    """Logit scale and relative-position bias added to an attention map (window or stripe, any two window sizes)."""

    def __init__(self, num_heads):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.full((num_heads, 1, 1), math.log(10.0)))
        self.cpb_mlp = CPB_MLP(2, num_heads)

    def forward(self, attn, table, index, mask):
        b_, h, n1, n2 = attn.shape
        attn = attn * torch.clamp(self.logit_scale, max=math.log(1.0 / 0.01)).exp()
        bias = self.cpb_mlp(table).view(-1, h)[index.view(-1)]
        bias = 16 * torch.sigmoid(bias.view(n1, n2, -1).permute(2, 0, 1).contiguous())
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, h, n1, n2) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, h, n1, n2)
        return attn


def _attn(q, k, v, transform, table, index, mask, reshape=True):
    b_, _, h, hd = q.shape
    attn = F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
    attn = transform(attn, table, index, mask).softmax(dim=-1)
    x = attn @ v
    return x.transpose(1, 2).reshape(b_, -1, h * hd) if reshape else x


class WindowAttention(nn.Module):
    def __init__(self, window_size, num_heads, window_shift=False):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        self.shift_size = window_size[0] // 2 if window_shift else 0
        self.attn_transform = AffineTransform(num_heads)

    def forward(self, qkv, x_size, table, index, mask):
        h, w = x_size
        b, length, c = qkv.shape
        qkv = qkv.view(b, h, w, c)
        if self.shift_size > 0:
            qkv = torch.roll(qkv, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        qkv = window_partition(qkv, self.window_size).view(-1, prod(self.window_size), c)
        b_, n, _ = qkv.shape
        qkv = qkv.reshape(b_, n, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        x = _attn(qkv[0], qkv[1], qkv[2], self.attn_transform, table, index, mask)
        x = window_reverse(x.view(-1, *self.window_size, c // 3), self.window_size, x_size)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        return x.view(b, length, c // 3)


class AnchorStripeAttention(nn.Module):
    """Stripe attention through anchors: anchors attend to the stripe, then the stripe attends to the anchors."""

    def __init__(self, stripe_size, stripe_groups, stripe_shift, num_heads, anchor_window_down_factor=1):
        super().__init__()
        self.stripe_size = stripe_size
        self.stripe_groups = stripe_groups
        self.stripe_shift = stripe_shift
        self.num_heads = num_heads
        self.anchor_window_down_factor = anchor_window_down_factor
        self.attn_transform1 = AffineTransform(num_heads)
        self.attn_transform2 = AffineTransform(num_heads)

    def forward(self, qkv, anchor, x_size, table, index_a2w, index_w2a, mask_a2w, mask_w2a):
        h, w = x_size
        b, _, c = qkv.shape
        qkv = qkv.view(b, h, w, c)
        ss, sh = stripe_info(self.stripe_size, self.stripe_groups, self.stripe_shift, x_size)
        df = self.anchor_window_down_factor
        ass, ash = [s // df for s in ss], [s // df for s in sh]
        if self.stripe_shift:
            qkv = torch.roll(qkv, shifts=(-sh[0], -sh[1]), dims=(1, 2))
            anchor = torch.roll(anchor, shifts=(-ash[0], -ash[1]), dims=(1, 2))
        qkv = window_partition(qkv, ss).view(-1, prod(ss), c)
        anchor = window_partition(anchor, ass).view(-1, prod(ass), c // 3)
        b_, n1, _ = qkv.shape
        n2 = anchor.shape[1]
        qkv = qkv.reshape(b_, n1, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        anchor = anchor.reshape(b_, n2, self.num_heads, -1).permute(0, 2, 1, 3)
        x = _attn(anchor, k, v, self.attn_transform1, table, index_a2w, mask_a2w, False)
        x = _attn(q, anchor, x, self.attn_transform2, table, index_w2a, mask_w2a)
        x = window_reverse(x.view(b_, *ss, c // 3), ss, x_size)
        if self.stripe_shift:
            x = torch.roll(x, shifts=sh, dims=(1, 2))
        return x.view(b, h * w, c // 3)


class QKVProjection(nn.Module):
    def __init__(self, dim, qkv_bias=True):
        super().__init__()
        self.body = nn.Linear(dim, dim * 3, bias=qkv_bias)

    def forward(self, x, x_size):
        return self.body(x)


class AnchorLinear(nn.Module):
    """Anchors: average pooling by the down factor, then a linear map to dim / 2 channels."""

    def __init__(self, in_channels, out_channels, down_factor, bias=True):
        super().__init__()
        self.down_factor = down_factor
        self.pooling = nn.AvgPool2d(down_factor, down_factor)
        self.reduction = nn.Linear(in_channels, out_channels, bias=bias)

    def forward(self, x, x_size):
        x = bchw_to_blc(self.pooling(blc_to_bchw(x, x_size)))
        return blc_to_bhwc(self.reduction(x), [s // self.down_factor for s in x_size])


class AnchorProjection(nn.Module):
    """The authors' AnchorProjection for anchor_proj_type "avgpool", one stage (the GRL-B configuration)."""

    def __init__(self, dim, anchor_window_down_factor):
        super().__init__()
        self.body = nn.ModuleList([AnchorLinear(dim, dim // 2, anchor_window_down_factor, True)])

    def forward(self, x, x_size):
        for m in self.body:
            x = m(x, x_size)
        return x


class MixedAttention(nn.Module):
    def __init__(self, dim, num_heads_w, num_heads_s, window_size, window_shift, stripe_size, stripe_groups,
                 stripe_shift, qkv_bias=True, anchor_window_down_factor=1):
        super().__init__()
        self.dim = dim
        self.qkv = QKVProjection(dim, qkv_bias)
        self.anchor = AnchorProjection(dim, anchor_window_down_factor)
        self.window_attn = WindowAttention(window_size, num_heads_w, window_shift)
        self.stripe_attn = AnchorStripeAttention(stripe_size, stripe_groups, stripe_shift, num_heads_s,
                                                 anchor_window_down_factor)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, x_size, t):
        c = x.shape[-1]
        qkv_window, qkv_stripe = torch.split(self.qkv(x, x_size), c * 3 // 2, dim=-1)
        anchor = self.anchor(x, x_size)
        x_window = self.window_attn(qkv_window, x_size, t["table_w"], t["index_w"], t["mask_w"])
        x_stripe = self.stripe_attn(qkv_stripe, anchor, x_size, t["table_s"], t["index_a2w"], t["index_w2a"],
                                    t["mask_a2w"], t["mask_w2a"])
        return self.proj(torch.cat([x_window, x_stripe], dim=-1))
