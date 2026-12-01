"""Flax layers on channels-last tensors [N, H, W, C] (the layout of the authors' code), with flax's weight names
(Conv / ConvTranspose / Dense / LayerNorm), and the jax.image.resize sampling the authors use."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):
    """flax nn.Conv, padding "SAME", on NHWC. weight is stored as torch's [out, in, kh, kw]."""

    def __init__(self, cin, cout, k=1, stride=1, bias=True):
        super().__init__()
        self.k, self.stride = k, stride
        self.weight = nn.Parameter(torch.empty(cout, cin, k, k))
        self.bias = nn.Parameter(torch.empty(cout)) if bias else None

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        k, s = self.k, self.stride
        pads = []
        for n in (x.shape[-1], x.shape[-2]):          # SAME padding as XLA: total = (ceil(n/s)-1)*s + k - n
            tot = max((math.ceil(n / s) - 1) * s + k - n, 0)
            pads += [tot // 2, tot - tot // 2]
        if any(pads):
            x = F.pad(x, pads)
        return F.conv2d(x, self.weight, self.bias, stride=s).permute(0, 2, 3, 1)


class ConvTranspose(nn.Module):
    """flax nn.ConvTranspose kernel 2, stride 2, "SAME" on NHWC. weight is torch's [in, out, 2, 2] (fold flips the
    flax kernel, which XLA applies without a flip)."""

    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cin, cout, 2, 2))
        self.bias = nn.Parameter(torch.empty(cout)) if bias else None

    def forward(self, x):
        return F.conv_transpose2d(x.permute(0, 3, 1, 2), self.weight, self.bias, stride=2).permute(0, 2, 3, 1)


def Dense(cin, cout, bias=True):
    return nn.Linear(cin, cout, bias=bias)


def LayerNorm(c):
    return nn.LayerNorm(c, eps=1e-6)


def gelu(x):
    return F.gelu(x, approximate="tanh")       # flax nn.gelu defaults to the tanh approximation


def block_images(x, fh, fw):
    """n (gh fh) (gw fw) c -> n (gh gw) (fh fw) c"""
    n, h, w, c = x.shape
    gh, gw = h // fh, w // fw
    return x.reshape(n, gh, fh, gw, fw, c).permute(0, 1, 3, 2, 4, 5).reshape(n, gh * gw, fh * fw, c)


def unblock_images(x, gh, gw, fh, fw):
    """n (gh gw) (fh fw) c -> n (gh fh) (gw fw) c"""
    n, _, _, c = x.shape
    return x.reshape(n, gh, gw, fh, fw, c).permute(0, 1, 3, 2, 4, 5).reshape(n, gh * fh, gw * fw, c)


def _weights(n_in, n_out, device, dtype):
    """jax.image.scale_and_translate weight matrix [n_in, n_out]: triangle kernel, antialias=True."""
    scale = n_out / n_in
    inv = 1.0 / scale
    ks = max(inv, 1.0)
    f = (torch.arange(n_out, device=device, dtype=dtype) + 0.5) * inv - 0.5
    xx = (f[None, :] - torch.arange(n_in, device=device, dtype=dtype)[:, None]).abs() / ks
    w = (1 - xx).clamp_min(0)
    tot = w.sum(0, keepdim=True)
    w = torch.where(tot.abs() > 1000 * torch.finfo(torch.float32).eps, w / torch.where(tot != 0, tot, 1), 0)
    ok = (f >= -0.5) & (f <= n_in - 0.5)
    return torch.where(ok[None, :], w, 0)


def resize_bilinear(x, oh, ow):
    """jax.image.resize(x, (n, oh, ow, c), "bilinear") (antialiased when shrinking), NHWC."""
    n, h, w, c = x.shape
    if (oh, ow) == (h, w):
        return x
    if oh != h:
        x = torch.einsum("nhwc,ho->nowc", x, _weights(h, oh, x.device, x.dtype))
    if ow != w:
        x = torch.einsum("nhwc,wo->nhoc", x, _weights(w, ow, x.device, x.dtype))
    return x


def resize_nearest(x, oh, ow):
    """jax.image.resize(..., "nearest"): source index floor((i + 0.5) * in / out), NHWC."""
    n, h, w, c = x.shape
    iy = ((torch.arange(oh, device=x.device, dtype=torch.float32) + 0.5) * (h / oh)).floor().long().clamp_max(h - 1)
    ix = ((torch.arange(ow, device=x.device, dtype=torch.float32) + 0.5) * (w / ow)).floor().long().clamp_max(w - 1)
    return x[:, iy][:, :, ix]
