"""The 3-D Swin layers of RVRT (network_rvrt.py): window attention, STL, STG, RSTB and RSTBWithInputConv, without
einops (Permute keeps the authors' Sequential indices)."""
from functools import reduce
from operator import mul

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ND_C, Mlp, Permute, make_layer


def window_partition(x, ws):
    B, D, H, W, C = x.shape
    x = x.view(B, D // ws[0], ws[0], H // ws[1], ws[1], W // ws[2], ws[2], C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, reduce(mul, ws), C)


def window_reverse(windows, ws, B, D, H, W):
    x = windows.view(B, D // ws[0], H // ws[1], W // ws[2], ws[0], ws[1], ws[2], -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, D, H, W, -1)


def get_window_size(x_size, window_size, shift_size=None):
    use_window_size = list(window_size)
    use_shift_size = list(shift_size) if shift_size is not None else None
    for i in range(len(x_size)):
        if x_size[i] <= window_size[i]:
            use_window_size[i] = x_size[i]
            if shift_size is not None:
                use_shift_size[i] = 0
    if shift_size is None:
        return tuple(use_window_size)
    return tuple(use_window_size), tuple(use_shift_size)


_MASKS = {}


def compute_mask(D, H, W, window_size, shift_size, device):
    """The shifted-window attention mask (cached per shape and device, as the authors' lru_cache)."""
    key = (D, H, W, tuple(window_size), tuple(shift_size), str(device))
    if key not in _MASKS:
        img_mask = torch.zeros((1, D, H, W, 1), device=device)
        cnt = 0
        for d in slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None):
            for h in slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None):
                for w in slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None):
                    img_mask[:, d, h, w, :] = cnt
                    cnt += 1
        mw = window_partition(img_mask, window_size).squeeze(-1)
        m = mw.unsqueeze(1) - mw.unsqueeze(2)
        _MASKS[key] = m.masked_fill(m != 0, float(-100.0)).masked_fill(m == 0, float(0.0))
    return _MASKS[key]


def relative_position_index(window_size):
    coords = torch.stack(torch.meshgrid(torch.arange(window_size[0]), torch.arange(window_size[1]),
                                        torch.arange(window_size[2]), indexing="ij"))
    cf = torch.flatten(coords, 1)
    rel = (cf[:, :, None] - cf[:, None, :]).permute(1, 2, 0).contiguous()
    rel[:, :, 0] += window_size[0] - 1
    rel[:, :, 1] += window_size[1] - 1
    rel[:, :, 2] += window_size[2] - 1
    rel[:, :, 0] *= (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
    rel[:, :, 1] *= (2 * window_size[2] - 1)
    return rel.sum(-1)


class WindowAttention(nn.Module):
    def __init__(self, dim, window_size, num_heads, qkv_bias=False, qk_scale=None):
        super().__init__()
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        n = (2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1)
        self.relative_position_bias_table = nn.Parameter(torch.empty(n, num_heads))
        # kept as a buffer (it is in the authors' checkpoints); built on the meta device it is rebuilt by the load
        self.register_buffer("relative_position_index", relative_position_index(window_size))
        self.qkv_self = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv_self(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index[:N, :N].reshape(-1)].reshape(N, N, -1)
        attn = attn + bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask[:, :N, :N].unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = F.softmax(attn, -1, dtype=q.dtype)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(x)


class STL(nn.Module):
    """Swin Transformer Layer: x (B, D, H, W, C)."""

    def __init__(self, dim, input_resolution, num_heads, window_size=(2, 8, 8), shift_size=(0, 0, 0), mlp_ratio=2.,
                 qkv_bias=True, qk_scale=None, act_layer=nn.GELU, norm_layer=nn.LayerNorm, **_):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(dim, window_size=window_size, num_heads=num_heads, qkv_bias=qkv_bias,
                                    qk_scale=qk_scale)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer)

    def forward_part1(self, x, mask_matrix):
        B, D, H, W, C = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.window_size, self.shift_size)
        x = self.norm1(x)
        pad_d1 = (window_size[0] - D % window_size[0]) % window_size[0]
        pad_b = (window_size[1] - H % window_size[1]) % window_size[1]
        pad_r = (window_size[2] - W % window_size[2]) % window_size[2]
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, pad_d1), mode="constant")
        _, Dp, Hp, Wp, _ = x.shape
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2]), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None
        attn_windows = self.attn(window_partition(shifted_x, window_size), mask=attn_mask)
        attn_windows = attn_windows.view(-1, *(window_size + (C,)))
        shifted_x = window_reverse(attn_windows, window_size, B, Dp, Hp, Wp)
        if any(i > 0 for i in shift_size):
            x = torch.roll(shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2]), dims=(1, 2, 3))
        else:
            x = shifted_x
        if pad_d1 > 0 or pad_r > 0 or pad_b > 0:
            x = x[:, :D, :H, :W, :]
        return x

    def forward(self, x, mask_matrix):
        x = x + self.forward_part1(x, mask_matrix)
        return x + self.mlp(self.norm2(x))


class STG(nn.Module):
    """Swin Transformer Group: x (B, C, D, H, W)."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size=(2, 8, 8), shift_size=None, mlp_ratio=2.,
                 qkv_bias=False, qk_scale=None, norm_layer=nn.LayerNorm, **_):
        super().__init__()
        self.window_size = list(window_size)
        self.shift_size = list(i // 2 for i in window_size) if shift_size is None else shift_size
        self.blocks = nn.ModuleList([
            STL(dim=dim, input_resolution=input_resolution, num_heads=num_heads, window_size=tuple(window_size),
                shift_size=(0, 0, 0) if i % 2 == 0 else tuple(self.shift_size), mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale, norm_layer=norm_layer)
            for i in range(depth)])

    def forward(self, x):
        B, C, D, H, W = x.shape
        window_size, shift_size = get_window_size((D, H, W), self.window_size, self.shift_size)
        x = x.permute(0, 2, 3, 4, 1)
        Dp = -(-D // window_size[0]) * window_size[0]
        Hp = -(-H // window_size[1]) * window_size[1]
        Wp = -(-W // window_size[2]) * window_size[2]
        attn_mask = compute_mask(Dp, Hp, Wp, window_size, shift_size, x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = x.view(B, D, H, W, -1)
        return x.permute(0, 4, 1, 2, 3)


class RSTB(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.residual_group = STG(**kwargs)
        self.linear = nn.Linear(kwargs["dim"], kwargs["dim"])

    def forward(self, x):
        return x + self.linear(self.residual_group(x).transpose(1, 4)).transpose(1, 4)


class RSTBWithInputConv(nn.Module):
    """A Conv3d, LayerNorm, num_blocks RSTB, LayerNorm: (n, t, in_channels, h, w) -> (n, t, dim, h, w)."""

    def __init__(self, in_channels=3, kernel_size=(1, 3, 3), stride=1, groups=1, num_blocks=2, **kwargs):
        super().__init__()
        kwargs.pop("use_checkpoint_attn", None)
        kwargs.pop("use_checkpoint_ffn", None)
        dim = kwargs["dim"]
        self.main = nn.Sequential(
            Permute(*ND_C),
            nn.Conv3d(in_channels, dim, kernel_size=kernel_size, stride=stride,
                      padding=(kernel_size[0] // 2, kernel_size[1] // 2, kernel_size[2] // 2), groups=groups),
            Permute(0, 2, 3, 4, 1),
            nn.LayerNorm(dim),
            Permute(0, 4, 1, 2, 3),
            make_layer(RSTB, num_blocks, **kwargs),
            Permute(0, 2, 3, 4, 1),
            nn.LayerNorm(dim),
            Permute(0, 1, 4, 2, 3))

    def forward(self, x):
        return self.main(x)
