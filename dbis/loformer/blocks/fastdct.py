"""dbisf-LoFormer: the whole-map orthonormal 2-D DCT-II and its inverse through the real FFT (Makhoul 1980), the same
linear maps as blocks/dct.py (two products with the n x n DCT matrices), in O(n log n) instead of O(n^2) per line.

Forward DCT-II of a line of even length N: v = (x[0], x[2], ..., x[N-2], x[N-1], ..., x[3], x[1]);
V = rfft(v); Z[k] = V[k] exp(-i pi k / 2N) for k = 0 .. N/2; X[k] = Re Z[k] (k <= N/2), X[N-m] = -Im Z[m] (0 < m < N/2);
then the orthonormal scale (sqrt(1/N) for k = 0, sqrt(2/N) otherwise). The inverse undoes every step:
Z[k] = X'[k] - i X'[N-k] (X'[N] = 0), V = Z exp(+i pi k / 2N), v = irfft(V), x[2n] = v[n], x[2n+1] = v[N-1-n].
Odd lengths (possible only at 1/8 for frames that are not a multiple of 16) use the matrix of blocks/dct.py.
The FFT runs in float32 (cuFFT); in float32 the result is within a few 1e-6 (relative) of the matrix products.
"""
import math

import torch

from .dct import dct_matrix

_TW = {}


def _twiddle(n, device):
    key = (n, str(device))
    t = _TW.get(key)
    if t is None:
        k = torch.arange(n // 2 + 1, dtype=torch.float64)
        w = torch.exp(-1j * math.pi * k / (2 * n))                    # exp(-i pi k / 2N)
        s = torch.full((n,), math.sqrt(2 / n), dtype=torch.float64)
        s[0] = math.sqrt(1 / n)
        t = (w.to(torch.complex64).to(device), s.float().to(device), (1 / s).float().to(device))
        _TW[key] = t
    return t


def dct_last(x):
    """Orthonormal DCT-II over the last dim (float32 in, float32 out)."""
    n = x.shape[-1]
    if n % 2:
        return x @ dct_matrix(n, x.device).T
    w, s, _ = _twiddle(n, x.device)
    v = torch.cat([x[..., ::2], x[..., 1::2].flip(-1)], -1)
    z = torch.fft.rfft(v, dim=-1) * w
    return torch.cat([z.real, -z.imag[..., 1:n // 2].flip(-1)], -1) * s


def idct_last(x):
    """The inverse of dct_last (orthonormal DCT-III) over the last dim."""
    n = x.shape[-1]
    if n % 2:
        return x @ dct_matrix(n, x.device)
    w, _, si = _twiddle(n, x.device)
    xt = x * si
    re = xt[..., :n // 2 + 1]
    im = torch.cat([torch.zeros_like(xt[..., :1]), xt[..., n // 2:].flip(-1)], -1).neg()
    v = torch.fft.irfft(torch.complex(re, im) * w.conj(), n=n, dim=-1)
    return torch.stack([v[..., :n // 2], v[..., n // 2:].flip(-1)], -1).flatten(-2)


def dct2(x):
    """x [..., H, W] float32 -> its 2-D orthonormal DCT (the same map as blocks/dct.DCT2x)."""
    y = dct_last(x)
    return dct_last(y.transpose(-1, -2)).transpose(-1, -2)


def idct2(x):
    """The inverse of dct2 (blocks/dct.IDCT2x)."""
    y = idct_last(x)
    return idct_last(y.transpose(-1, -2)).transpose(-1, -2)
