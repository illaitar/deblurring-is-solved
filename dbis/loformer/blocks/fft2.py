"""dbisf-LoFormer: the whole-map orthonormal 2-D DCT-II and its inverse on channels-last maps [B, H, W, C] through one
2-D real FFT (Makhoul 1980), the same linear maps as blocks/dct.py (the products with the n x n DCT matrices).

Forward: v = x with rows and columns reordered (even indices ascending, then odd indices descending), V = rfft2(v)
(half spectrum along W), and with w_N(k) = exp(-i pi k / 2N), A = V(k1, k2), B = conj V(-k1, k2) (= V(k1, N2 - k2)),
P = w1 w2 A, Q = w1 conj(w2) B:  X[k1, k2] = Re(P + Q) / 2 (k2 <= N2/2),  X[k1, N2 - k2] = -Im(P - Q) / 2
(0 < k2 < N2/2); then the orthonormal scales.
Inverse: with X' the unscaled coefficients (X'[N] = 0), V(k1, k2) = conj(w1 w2) [X'(k1, k2) - X'(N1-k1, N2-k2)
- i (X'(N1-k1, k2) + X'(k1, N2-k2))] for k2 <= N2/2, v = irfft2(V), and the reordering undone.
Every reordering is a strided slice, a flip or a concatenation (no index tensors), so torch.compile fuses them with the
transposes between [B, H, W, C] and the contiguous [B, C, H, W] map the FFT runs on (float32, cuFFT).
Both sides must be even (the caller uses the float32 matrix products otherwise).
"""
import math

import torch

_T = {}


def tables(n1, n2, device):
    key = (n1, n2, str(device))
    t = _T.get(key)
    if t is None:
        k1 = torch.arange(n1, dtype=torch.float64)
        k2 = torch.arange(n2 // 2 + 1, dtype=torch.float64)
        a1 = -math.pi * k1 / (2 * n1)
        a2 = -math.pi * k2 / (2 * n2)
        c = torch.exp(1j * (a1[:, None] + a2[None, :]))               # w1 w2
        d = torch.exp(1j * (a1[:, None] - a2[None, :]))               # w1 conj(w2)
        s1 = torch.full((n1,), math.sqrt(2 / n1), dtype=torch.float64)
        s1[0] = math.sqrt(1 / n1)
        s2 = torch.full((n2,), math.sqrt(2 / n2), dtype=torch.float64)
        s2[0] = math.sqrt(1 / n2)
        s = s1[:, None] * s2[None, :]
        f = lambda z: z.float().to(device)                            # noqa: E731
        t = {"cr": f(c.real), "ci": f(c.imag), "dr": f(d.real), "di": f(d.imag), "s": f(s), "si": f(1 / s),
             "ir": f(c.real / (n1 * n2)), "ii": f(-c.imag / (n1 * n2))}     # conj(w1 w2) / (N1 N2): irfft2 unscaled
        _T[key] = t
    return t


def _fold(v, d):
    """Even indices ascending, then odd indices descending, along dim d."""
    return torch.cat([_ev(v, d, 0), _ev(v, d, 1).flip(d)], d)


def _ev(v, d, o):
    idx = [slice(None)] * v.dim()
    idx[d] = slice(o, None, 2)
    return v[tuple(idx)]


def _unfold(v, d):
    """The inverse of _fold along dim d: x[2n] = v[n], x[2n + 1] = v[N - 1 - n]."""
    n = v.shape[d]
    a, b = v.narrow(d, 0, n // 2), v.narrow(d, n // 2, n // 2).flip(d)
    return torch.stack([a, b], d + 1).flatten(d, d + 1)


def _rev0(v, d):
    """u[k] = v[N - k] with v[N] = 0 (k = 0 .. N - 1) along dim d."""
    return torch.cat([torch.zeros_like(v.narrow(d, 0, 1)), v.narrow(d, 1, v.shape[d] - 1).flip(d)], d)


def dct2(x):
    """x [B, H, W, C] float32 -> its orthonormal 2-D DCT over (H, W), [B, H, W, C] float32."""
    b, n1, n2, c = x.shape
    t = tables(n1, n2, x.device)
    v = _fold(_fold(x.permute(0, 3, 1, 2), 2), 3).contiguous()                   # [B, C, H, W]
    vr = torch.view_as_real(torch.fft.rfft2(v))                                 # [B, C, H, W/2+1, 2]
    ar, ai = vr[..., 0], vr[..., 1]
    m = torch.cat([vr[:, :, :1], vr[:, :, 1:].flip(2)], 2)                      # V(-k1, k2)
    br, bi = m[..., 0], -m[..., 1]
    cr, ci, dr, di = t["cr"], t["ci"], t["dr"], t["di"]
    pr, pi = cr * ar - ci * ai, cr * ai + ci * ar
    qr, qi = dr * br - di * bi, dr * bi + di * br
    e = 0.5 * (pr + qr)
    f = -0.5 * (pi - qi)
    h = n2 // 2
    out = torch.cat([e, f[..., 1:h].flip(-1)], -1) * t["s"]                     # [B, C, H, W]
    return out.permute(0, 2, 3, 1)


def idct2(x):
    """The inverse of dct2: x [B, H, W, C] float32 (DCT coefficients) -> the map."""
    b, n1, n2, c = x.shape
    t = tables(n1, n2, x.device)
    h = n2 // 2
    xt = x.permute(0, 3, 1, 2) * t["si"]                                        # [B, C, H, W], unscaled
    rf = _rev0(xt, 2)                                                           # X'(N1 - k1, k2)
    a = xt[..., : h + 1]
    cc = rf[..., : h + 1]
    dd = _rev0(xt, 3)[..., : h + 1]                                             # X'(k1, N2 - k2)
    bb = _rev0(rf, 3)[..., : h + 1]                                             # X'(N1 - k1, N2 - k2)
    zr, zi = a - bb, -(cc + dd)
    cr, ci = t["ir"], t["ii"]                                                   # conj(w1 w2) / (N1 N2)
    vr, vi = cr * zr - ci * zi, cr * zi + ci * zr
    v = torch.fft.irfft2(torch.complex(vr, vi), s=(n1, n2), norm="forward")                     # [B, C, H, W]
    return _unfold(_unfold(v, 2), 3).permute(0, 2, 3, 1)
