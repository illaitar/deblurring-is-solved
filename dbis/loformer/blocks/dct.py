"""Whole-map orthonormal 2-D DCT-II and its inverse as two matrix products (the authors' DCT2x / IDCT2x of
basicsr/models/archs/dct_util.py). The DCT matrices depend on the map size, so they are built on first use and cached
per (size, device); they are not weights."""
import math

import torch
import torch.nn as nn

_CACHE = {}


def dct_matrix(n, device):
    """n x n DCT-II matrix, rows = frequencies, orthonormal (as get_dctMatrix: float64, then float32)."""
    key = (n, str(device))
    m = _CACHE.get(key)
    if m is None:
        i = torch.arange(n, dtype=torch.float64).view(-1, 1)
        j = torch.arange(n, dtype=torch.float64).view(1, -1)
        m = torch.cos(math.pi * i * (2 * j + 1) / (2 * n)) * math.sqrt(2 / n)
        m[0, :] = math.sqrt(1 / n)
        m = m.float().to(device)
        _CACHE[key] = m
    return m


class DCT2x(nn.Module):
    """x [..., H, W] -> its 2-D DCT over (H, W)."""

    def forward(self, x):
        mh, mw = dct_matrix(x.shape[-2], x.device), dct_matrix(x.shape[-1], x.device)
        x = (x @ mw.T).contiguous()
        x = (x.transpose(-1, -2) @ mh.T).contiguous()
        return x.transpose(-1, -2).contiguous()


class IDCT2x(nn.Module):
    """The inverse of DCT2x."""

    def forward(self, x):
        mh, mw = dct_matrix(x.shape[-2], x.device), dct_matrix(x.shape[-1], x.device)
        x = (x @ mw).contiguous()
        x = (x.transpose(-1, -2) @ mh).contiguous()
        return x.transpose(-1, -2).contiguous()
