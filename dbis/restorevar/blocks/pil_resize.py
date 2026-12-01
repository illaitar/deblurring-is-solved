"""PIL's Lanczos resampling (Pillow Resample.c, ImagingResample) in torch: the authors resize the frame to 512 x 512 with
PIL (8-bit image, fixed-point coefficients) and the benchmark resizes the output back with PIL in mode "F" (float32
pixels, double coefficients). Horizontal pass first, then vertical, as Pillow does."""
import math

import torch

PRECISION_BITS = 32 - 8 - 2


def _lanczos(x):
    def sinc(v):
        if v == 0.0:
            return 1.0
        v = v * math.pi
        return math.sin(v) / v
    return sinc(x) * sinc(x / 3.0) if -3.0 <= x < 3.0 else 0.0


def coeffs(in_size, out_size):
    """[out_size, in_size] float64 matrix of Pillow's precompute_coeffs (box = the whole axis, support 3)."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 3.0 * filterscale
    ss = 1.0 / filterscale
    m = torch.zeros(out_size, in_size, dtype=torch.float64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        k = [_lanczos((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = sum(k)
        for x in range(xmax):
            m[xx, xmin + x] = k[x] / ww if ww != 0.0 else k[x]
    return m


def _fixed(m):
    """normalize_coeffs_8bpc: round half away from zero to 22 fractional bits (C cast truncates)."""
    s = m * (1 << PRECISION_BITS)
    return torch.where(m < 0, torch.trunc(s - 0.5), torch.trunc(s + 0.5))


def resize_u8(x, h, w):
    """x [C, H, W] integer-valued (0..255) float tensor -> [C, h, w] integer-valued float64, as PIL resize LANCZOS of an
    8-bit image (clip8 after each pass)."""
    c, H, W = x.shape
    t = x.double()
    if W != w:
        k = _fixed(coeffs(W, w)).to(x.device)
        t = (torch.matmul(t, k.t()) + (1 << (PRECISION_BITS - 1))).div(1 << PRECISION_BITS).floor().clamp(0, 255)
    if H != h:
        k = _fixed(coeffs(H, h)).to(x.device)
        t = (torch.matmul(k, t) + (1 << (PRECISION_BITS - 1))).div(1 << PRECISION_BITS).floor().clamp(0, 255)
    return t


def resize_f32(x, h, w):
    """x [C, H, W] float32 -> [C, h, w] float32, as PIL resize LANCZOS in mode "F" per channel (double accumulation,
    float32 between the passes)."""
    c, H, W = x.shape
    t = x.float()
    if W != w:
        t = torch.matmul(t.double(), coeffs(W, w).to(x.device).t()).float()
    if H != h:
        t = torch.matmul(coeffs(H, h).to(x.device), t.double()).float()
    return t
