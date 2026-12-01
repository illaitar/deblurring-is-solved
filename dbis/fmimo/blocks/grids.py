"""The authors' test-time tiling of FMIMO-UNet (FMIMOUNet.grids / get_overlap_matrix / grids_inverse with train_size
256, overlap 32): square tiles of the training size, the last row and column shifted to end at the border, linear
ramps over the overlaps and over the extra overlap of the last row / column, summed without normalisation. Kept as
the authors wrote it (including its weighting at the borders), so outputs match theirs."""
import torch


def grids(x, k, overlap):
    """x (1, 3, H, W) -> (tiles (n, 3, k1, k2), plan)."""
    b, c, h, w = x.shape
    assert b == 1, "the authors' tiling takes one frame per call"
    k1, k2 = min(h, k), min(w, k)
    s1, s2 = k1 - overlap, k2 - overlap
    nr = (h - overlap - 1) // s1 + 1
    nc = (w - overlap - 1) // s2 + 1
    step_j = k2 if nc == 1 else s2
    step_i = k1 if nr == 1 else s1
    parts, idx = [], []
    i, last_i = 0, False
    while i < h and not last_i:
        j = 0
        if i + k1 >= h:
            i, last_i = h - k1, True
        last_j = False
        while j < w and not last_j:
            if j + k2 >= w:
                j, last_j = w - k2, True
            parts.append(x[:, :, i:i + k1, j:j + k2])
            idx.append((i, j))
            j += step_j
        i += step_i
    plan = dict(shape=(b, c, h, w), k1=k1, k2=k2, idx=idx, ek1=nr * s1 + overlap * 2 - h,
                ek2=nc * s2 + overlap * 2 - w, ov=overlap)
    return torch.cat(parts, dim=0), plan


def grids_inverse(outs, p):
    """Blend the tile outputs back into one frame as the authors do (outs is modified in place)."""
    b, c, h, w = p["shape"]
    k1, k2, ov, ek1, ek2 = p["k1"], p["k2"], p["ov"], p["ek1"], p["ek2"]
    dev = outs.device
    lw1 = torch.linspace(1., 0., ov).view(1, 1, ov).to(dev)
    lw2 = torch.linspace(0., 1., ov).view(1, 1, ov).to(dev)
    lh1 = torch.linspace(1., 0., ov).view(1, ov, 1).to(dev)
    lh2 = torch.linspace(0., 1., ov).view(1, ov, 1).to(dev)
    ew1 = torch.linspace(1., 0., ek2).view(1, 1, ek2).to(dev)
    ew2 = torch.linspace(0., 1., ek2).view(1, 1, ek2).to(dev)
    eh1 = torch.linspace(1., 0., ek1).view(1, ek1, 1).to(dev)
    eh2 = torch.linspace(0., 1., ek1).view(1, ek1, 1).to(dev)
    preds = torch.zeros((b, c, h, w), dtype=outs.dtype, device=dev)
    for n, (i, j) in enumerate(p["idx"]):
        if i != 0 and i + k1 != h:
            outs[n, :, :ov, :] *= lh2
        if i + k1 * 2 - ek1 < h:
            outs[n, :, -ov:, :] *= lh1
        if i + k1 == h:
            outs[n, :, :ek1, :] *= eh2
        if i + k1 * 2 - ek1 == h:
            outs[n, :, -ek1:, :] *= eh1
        if j != 0 and j + k2 != w:
            outs[n, :, :, :ov] *= lw2
        if j + k2 * 2 - ek2 < w:
            outs[n, :, :, -ov:] *= lw1
        if j + k2 == w:
            outs[n, :, :, :ek2] *= ew2
        if j + k2 * 2 - ek2 == w:
            outs[n, :, :, -ek2:] *= ew1
        preds[0, :, i:i + k1, j:j + k2] += outs[n]
    return preds
