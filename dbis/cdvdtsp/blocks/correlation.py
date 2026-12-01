"""The PWC-Net cost volume of CDVD-TSP (model/correlation.py: a CuPy kernel), in plain PyTorch.

Output channel k = 9 * (dy + 4) + (dx + 4), dx, dy in -4..4: mean over channels of first(y, x) * second(y + dy, x + dx),
second zero outside the frame. exact=True rounds as the kernel does: 32 threads, thread j sums channels j, j + 32, ...
with fused multiply-adds (emulated in float64: the float32 product is exact there), then thread 0 adds the 32 partial
sums in order and divides by the channel count. Inputs are cast to float32 (the kernel reads float*)."""
import torch
import torch.nn.functional as F


def correlation(first, second, exact=True):
    first, second = first.float(), second.float()
    b, c, h, w = first.shape
    p2 = F.pad(second, (4, 4, 4, 4))
    shifts = torch.stack([p2[:, :, dy:dy + h, dx:dx + w] for dy in range(9) for dx in range(9)], 1)  # b 81 c h w
    if not exact:
        return (first[:, None] * shifts).sum(2) / c
    g = -(-c // 32)
    if g * 32 != c:
        first = F.pad(first, (0, 0, 0, 0, 0, g * 32 - c))
        shifts = F.pad(shifts, (0, 0, 0, 0, 0, g * 32 - c))
    a = first.view(b, 1, g, 32, h, w)
    s = shifts.view(b, 81, g, 32, h, w)
    acc = a[:, :, 0] * s[:, :, 0]                                    # fma(a, b, 0) = round(a * b)
    for i in range(1, g):
        acc = (acc.double() + a[:, :, i].double() * s[:, :, i].double()).float()
    total = acc[:, :, 0]
    for i in range(1, 32):
        total = total + acc[:, :, i]
    return total / float(c)
