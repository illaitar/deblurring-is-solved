"""The DINOv2 input of the authors, in torch: transformers' BitImageProcessor (slow; `use_fast=True` falls back to it in
transformers 4.48) with do_rescale=False, do_center_crop=False, size={"shortest_edge": s}. For a float frame in [0, 1]
it does: x * 255 (float64, then float32) truncated to uint8, Pillow's BICUBIC resize of the uint8 image (fixed-point
coefficients, horizontal pass first, each pass rounded to uint8), * (1/255) (float64, then float32), then
(x - mean) / std in float32. pil_bicubic_resize repeats Pillow's Resample.c (8 bpc) bit for bit in integer arithmetic.
"""
import math

import torch

_PREC = 22                                     # Pillow: PRECISION_BITS = 32 - 8 - 2
_cache = {}


def _bicubic(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1
    if x < 2.0:
        return (((x - 5) * x + 8) * x - 4) * a
    return 0.0


def _coeffs(in_size, out_size):
    """Pillow precompute_coeffs + normalize_coeffs_8bpc for the bicubic filter (support 2) -> (index, weight) [out, k]."""
    key = (in_size, out_size)
    if key in _cache:
        return _cache[key]
    scale = in_size / out_size
    fscale = max(scale, 1.0)
    support = 2.0 * fscale
    ksize = int(math.ceil(support)) * 2 + 1
    ss = 1.0 / fscale
    idx = torch.zeros(out_size, ksize, dtype=torch.long)
    wts = torch.zeros(out_size, ksize, dtype=torch.long)
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        k = [_bicubic((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = 0.0
        for w in k:
            ww += w
        if ww != 0.0:
            k = [w / ww for w in k]
        for x, w in enumerate(k):
            idx[xx, x] = xmin + x
            wts[xx, x] = int(-0.5 + w * (1 << _PREC)) if w < 0 else int(0.5 + w * (1 << _PREC))
    _cache[key] = (idx, wts)
    return idx, wts


def _pass(x, idx, wts, dim):
    """One Pillow pass along dim (-1: horizontal, -2: vertical) of an int64 image [..., H, W]."""
    idx, wts = idx.to(x.device), wts.to(x.device)
    if dim == -2:
        x = x.transpose(-1, -2)
    g = x[..., idx]                                  # [..., rows, out, k]
    s = (g * wts).sum(-1) + (1 << (_PREC - 1))
    out = torch.where(s >= (1 << _PREC << 8), torch.full_like(s, 255),
                      torch.where(s <= 0, torch.zeros_like(s), s >> _PREC))
    return out.transpose(-1, -2) if dim == -2 else out


def pil_bicubic_resize(u8, size):
    """u8: integer tensor [..., H, W] with values 0..255 -> int64 [..., oh, ow] as PIL Image.resize(BICUBIC)."""
    oh, ow = size
    x = u8.long()
    h, w = x.shape[-2:]
    if ow != w:
        x = _pass(x, *_coeffs(w, ow), dim=-1)
    if oh != h:
        x = _pass(x, *_coeffs(h, oh), dim=-2)
    return x


def resize_output_size(h, w, short):
    """transformers get_resize_output_image_size(default_to_square=False): shortest edge -> short, the other int()."""
    if w <= h:
        return int(short * h / w), short
    return short, int(short * w / h)


def dino_pixel_values(img, short, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """img [B, 3, H, W] float in [0, 1] -> pixel_values [B, 3, h', w'] float32 (shortest edge `short`)."""
    u8 = (img.double() * 255).float().to(torch.uint8)       # rescale(., 255) -> float32, astype(uint8): truncation
    oh, ow = resize_output_size(img.shape[-2], img.shape[-1], short)
    r = pil_bicubic_resize(u8, (oh, ow))
    x = (r.double() * (1 / 255)).float()
    m = torch.tensor(mean, dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s
