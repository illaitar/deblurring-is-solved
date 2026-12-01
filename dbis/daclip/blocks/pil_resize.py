"""The CLIP input of DA-CLIP (data/util.py clip_transform): the frame to uint8 by truncation, torchvision
Resize(224, BICUBIC) of the PIL image, CenterCrop(224), ToTensor, CLIP Normalize. PIL's 8-bit bicubic resampling
(libImaging/Resample.c: separable, horizontal pass first, fixed-point coefficients with 22 bits, rounding and clipping
to uint8 after each pass) is reproduced here in integer arithmetic, bit for bit, without PIL."""
import math

import torch

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
_PREC = 22


def _bicubic(x, a=-0.5):
    x = abs(x)
    if x < 1.0:
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    if x < 2.0:
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a
    return 0.0


def _coeffs(in_size, out_size):
    """Resample.c precompute_coeffs + normalize_coeffs_8bpc -> (index [out, k], int weight [out, k])."""
    scale = in_size / out_size
    fscale = max(scale, 1.0)
    support = 2.0 * fscale
    ksize = int(math.ceil(support)) * 2 + 1
    idx, wts = [], []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / fscale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size) - xmin
        k = [_bicubic((x + xmin - center + 0.5) * ss) for x in range(xmax)]
        ww = sum(k)
        k = [v / ww if ww != 0.0 else v for v in k]
        k = [int(-0.5 + v * (1 << _PREC)) if v < 0 else int(0.5 + v * (1 << _PREC)) for v in k]
        idx.append([xmin + i for i in range(xmax)] + [xmin] * (ksize - xmax))
        wts.append(k + [0] * (ksize - xmax))
    return torch.tensor(idx), torch.tensor(wts, dtype=torch.int64)


def _pass(img, out_size, dim):
    """img int64 [C, H, W]; resample along dim (2 = width, 1 = height)."""
    idx, w = _coeffs(img.shape[dim], out_size)
    idx, w = idx.to(img.device), w.to(img.device)
    src = img.index_select(dim, idx.reshape(-1))
    if dim == 2:
        src = src.reshape(img.shape[0], img.shape[1], out_size, -1)
        acc = (src * w).sum(-1)
    else:
        src = src.reshape(img.shape[0], out_size, -1, img.shape[2])
        acc = (src * w[None, :, :, None]).sum(2)
    acc = acc + (1 << (_PREC - 1))
    return torch.div(acc, 1 << _PREC, rounding_mode="floor").clamp_(0, 255)


def clip_input(x, size=224):
    """x [1, 3, H, W] float in [0, 1] -> [1, 3, 224, 224] normalised CLIP input (float32, on x's device)."""
    dev = x.device
    img = (x[0].float().cpu() * 255).to(torch.uint8).to(torch.int64)    # as the authors: on the CPU    # numpy astype(uint8): truncation (x >= 0)
    h, w = img.shape[1:]
    if w <= h:
        ow, oh = size, int(size * h / w)
    else:
        oh, ow = size, int(size * w / h)
    if (oh, ow) != (h, w):
        if ow != w:
            img = _pass(img, ow, 2)
        if oh != h:
            img = _pass(img, oh, 1)
    top, left = int(round((oh - size) / 2.0)), int(round((ow - size) / 2.0))
    img = img[:, top:top + size, left:left + size].float().div(255)
    m = torch.tensor(MEAN).view(3, 1, 1)
    s = torch.tensor(STD).view(3, 1, 1)
    return ((img - m) / s)[None].to(dev)
