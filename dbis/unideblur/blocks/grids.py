"""The overlapping patches of UniDeblur's kernel branch: uniDeblur.grids / get_overlap_matrix / grids_inverse of the
authors (eval path, overlap > 0), without the state the authors keep on the module between calls.

grids cuts a feature map into k x k patches that start every k - overlap pixels, the last row and column moved back
to end at the border. grids_inverse ramps every patch linearly over the overlaps (and over the larger overlap ek of
the moved last row / column) and adds the patches up in the authors' order. As the authors', the ramps of the last
row / column overlap the ordinary ramp of the patch before, so the weights sum to 1 only up to about 1 % at some
sizes (1.000 to 1.008 at 720 x 1280): kept as it is, it is part of the network the checkpoints were tested with."""
import torch


def grids(x, ker, overlap):
    """x (b, c, h, w) -> (patches (b * n, c, k1, k2), layout for grids_inverse)."""
    b, c, h, w = x.shape
    k1, k2 = min(h, ker[0]), min(w, ker[1])
    stride = (k1 - overlap[0], k2 - overlap[1])
    num_row = (h - overlap[0] - 1) // stride[0] + 1
    num_col = (w - overlap[1] - 1) // stride[1] + 1
    step_j = k2 if num_col == 1 else stride[1]
    step_i = k1 if num_row == 1 else stride[0]
    parts, idxes = [], []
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
            idxes.append((i, j))
            j = j + step_j
        i = i + step_i
    parts = torch.stack(parts, dim=1).view(-1, c, k1, k2)
    return parts, (b, c, h, w, k1, k2, num_row, num_col, stride, overlap, idxes)


def _ramp(a, b, n, shape, device):
    # the authors make the ramps with torch.linspace on the CPU and move them to the device
    return torch.linspace(a, b, n).view(shape).to(device)


def grids_inverse(outs, layout):
    """Patches (b * n, c, k1, k2) -> the map (b, c, h, w) in float32 (the authors' preds)."""
    b, c, h, w, k1, k2, nr, nc, stride, ov, idxes = layout
    dev = outs.device
    preds = torch.zeros((b, c, h, w), device=dev, dtype=torch.float32)
    outs = outs.clone().view(b, len(idxes), -1, k1, k2)
    ek1 = nr * stride[0] + ov[0] * 2 - h
    ek2 = nc * stride[1] + ov[1] * 2 - w
    w1, w2 = _ramp(1., 0., ov[1], (1, 1, 1, ov[1]), dev), _ramp(0., 1., ov[1], (1, 1, 1, ov[1]), dev)
    h1, h2 = _ramp(1., 0., ov[0], (1, 1, ov[0], 1), dev), _ramp(0., 1., ov[0], (1, 1, ov[0], 1), dev)
    if ek1 > 0:
        eh1, eh2 = _ramp(1., 0., ek1, (1, 1, ek1, 1), dev), _ramp(0., 1., ek1, (1, 1, ek1, 1), dev)
    if ek2 > 0:
        ew1, ew2 = _ramp(1., 0., ek2, (1, 1, 1, ek2), dev), _ramp(0., 1., ek2, (1, 1, 1, ek2), dev)
    for cnt, (i, j) in enumerate(idxes):
        if ov[0] > 0:
            if i != 0 and i + k1 != h:
                outs[:, cnt, :, :ov[0], :] = torch.mul(outs[:, cnt, :, :ov[0], :], h2)
            if i + k1 * 2 - ek1 < h:
                outs[:, cnt, :, -ov[0]:, :] = torch.mul(outs[:, cnt, :, -ov[0]:, :], h1)
        if ek1 > 0:
            if i + k1 == h and i != 0:
                outs[:, cnt, :, :ek1, :] = torch.mul(outs[:, cnt, :, :ek1, :], eh2)
            if i + k1 * 2 - ek1 == h:
                outs[:, cnt, :, -ek1:, :] = torch.mul(outs[:, cnt, :, -ek1:, :], eh1)
        if ov[1] > 0:
            if j != 0 and j + k2 != w:
                outs[:, cnt, :, :, :ov[1]] = torch.mul(outs[:, cnt, :, :, :ov[1]], w2)
            if j + k2 * 2 - ek2 < w:
                outs[:, cnt, :, :, -ov[1]:] = torch.mul(outs[:, cnt, :, :, -ov[1]:], w1)
        if ek2 > 0:
            if j + k2 == w and j != 0:
                outs[:, cnt, :, :, :ek2] = torch.mul(outs[:, cnt, :, :, :ek2], ew2)
            if j + k2 * 2 - ek2 == w:
                outs[:, cnt, :, :, -ek2:] = torch.mul(outs[:, cnt, :, :, -ek2:], ew1)
        preds[:, :, i:i + k1, j:j + k2] += outs[:, cnt, :, :, :].float()
    return preds
