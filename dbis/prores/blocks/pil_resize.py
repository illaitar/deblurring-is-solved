"""Pillow's bicubic Image.resize of an 8-bit RGB image, bit for bit, in PyTorch (libImaging/Resample.c: separable,
horizontal pass then vertical, coefficients normalised to 22-bit integers, each pass rounded and clipped to uint8).
The integer sums are done in float64, where they are exact."""

import torch

_PRECISION_BITS = 32 - 8 - 2


def _bicubic(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _coeffs(in_size, out_size):
    """[out_size, in_size] matrix of Pillow's integer coefficients (as float64)."""
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = 2.0 * filterscale
    ss = 1.0 / filterscale
    m = torch.zeros(out_size, in_size, dtype=torch.float64)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        k = [_bicubic((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = sum(k)
        if ww != 0.0:
            k = [w / ww for w in k]
        for x, w in enumerate(k):
            m[xx, xmin + x] = float(int(w * (1 << _PRECISION_BITS) + (-0.5 if w < 0 else 0.5)))
    return m


def _pass(x, m):
    """x [..., n] integer-valued float64, m [out, n] -> [..., out] uint8 values (as float64)."""
    s = x @ m.t() + float(1 << (_PRECISION_BITS - 1))
    return torch.floor(s / float(1 << _PRECISION_BITS)).clamp_(0, 255)


def pil_bicubic_resize(x, size):
    """x [B, C, H, W] with integer values 0..255 (any float dtype) -> [B, C, size, size] float64, as
    Image.fromarray(uint8 HWC).resize((size, size)) (Pillow's default filter for resize: BICUBIC)."""
    with torch.autocast(x.device.type, enabled=False):
        x = x.double()
        h, w = x.shape[-2:]
        if w != size:
            x = _pass(x, _coeffs(w, size).to(x.device))
        if h != size:
            x = _pass(x.transpose(-1, -2), _coeffs(h, size).to(x.device)).transpose(-1, -2)
        return x


