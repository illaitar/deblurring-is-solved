"""Layout helpers and the derived tensors of GRL's attention (the authors' models/common/ops.py and the
set_table_index_mask of models/networks/grl.py): relative-coordinate tables, relative-position indices and the
shifted-window masks. They follow from the input size alone, so they are built per size and never stored in the
weights."""
from math import prod

import torch


def bchw_to_bhwc(x):
    return x.permute(0, 2, 3, 1)


def bchw_to_blc(x):
    return x.flatten(2).transpose(1, 2)


def blc_to_bchw(x, x_size):
    b, _, c = x.shape
    return x.transpose(1, 2).view(b, c, *x_size)


def blc_to_bhwc(x, x_size):
    b, _, c = x.shape
    return x.view(b, *x_size, c)


def window_partition(x, ws):
    b, h, w, c = x.shape
    x = x.view(b, h // ws[0], ws[0], w // ws[1], ws[1], c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws[0], ws[1], c)


def window_reverse(windows, ws, img_size):
    h, w = img_size
    b = int(windows.shape[0] / (h * w / ws[0] / ws[1]))
    x = windows.view(b, h // ws[0], w // ws[1], ws[0], ws[1], -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


def stripe_info(stripe_size_in, stripe_groups_in, stripe_shift, input_resolution):
    """(stripe size, shift size) per axis (the authors' _get_stripe_info)."""
    stripe_size, shift_size = [], []
    for s, g, d in zip(stripe_size_in, stripe_groups_in, input_resolution):
        if g is None:
            stripe_size.append(s)
            shift_size.append(s // 2 if stripe_shift else 0)
        else:
            stripe_size.append(d // g)
            shift_size.append(0 if g == 1 else d // (g * 2))
    return stripe_size, shift_size


def _fill_window(input_resolution, ws, shift):
    img_mask = torch.zeros((1, *input_resolution, 1))
    hs = (slice(0, -ws[0]), slice(-ws[0], -shift[0]), slice(-shift[0], None))
    wsl = (slice(0, -ws[1]), slice(-ws[1], -shift[1]), slice(-shift[1], None))
    cnt = 0
    for h in hs:
        for w in wsl:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    return window_partition(img_mask, ws).view(-1, prod(ws))


def _neg100(m):
    return m.masked_fill(m != 0, float(-100.0)).masked_fill(m == 0, float(0.0))


def calculate_mask(input_resolution, ws, shift):
    mw = _fill_window(input_resolution, ws, shift)
    return _neg100(mw.unsqueeze(1) - mw.unsqueeze(2))


def calculate_mask_all(input_resolution, ws, shift, df=1, window_to_anchor=True):
    ar = [s // df for s in input_resolution]
    aws = [s // df for s in ws]
    ash = [s // df for s in shift]
    mw = _fill_window(input_resolution, ws, shift)
    ma = _fill_window(ar, aws, ash)
    m = mw.unsqueeze(2) - ma.unsqueeze(1) if window_to_anchor else ma.unsqueeze(2) - mw.unsqueeze(1)
    return _neg100(m)


def _meshgrid_coords(start, end):
    ch = torch.arange(start[0], end[0])
    cw = torch.arange(start[1], end[1])
    return torch.flatten(torch.stack(torch.meshgrid([ch, cw], indexing="ij")), 1)


def relative_coords_table(ws, pws=(0, 0), df=1):
    """The authors' get_relative_coords_table_all."""
    aws = [w // df for w in ws]
    paws = [w // df for w in pws]
    ts_p = [w1 - 1 - (w1 - w2) // 2 for w1, w2 in zip(ws, aws)]
    ts_n = [-(w2 - 1) - (w1 - w2) // 2 for w1, w2 in zip(ws, aws)]
    pts = [w1 - 1 - (w1 - w2) // 2 for w1, w2 in zip(pws, paws)]
    ch = torch.arange(ts_n[0], ts_p[0] + 1, dtype=torch.float32)
    cw = torch.arange(ts_n[1], ts_p[1] + 1, dtype=torch.float32)
    table = torch.stack(torch.meshgrid([ch, cw], indexing="ij")).permute(1, 2, 0).contiguous().unsqueeze(0)
    if pts[0] > 0:
        table[:, :, :, 0] /= pts[0]
        table[:, :, :, 1] /= pts[1]
    else:
        table[:, :, :, 0] /= ts_p[0]
        table[:, :, :, 1] /= ts_p[1]
    table *= 8
    return torch.sign(table) * torch.log2(torch.abs(table) + 1.0) / 3.0   # np.log2(8) == 3.0 exactly


def relative_position_index(ws, df=1, window_to_anchor=True):
    """The authors' get_relative_position_index_simple."""
    aws = [w // df for w in ws]
    coords = _meshgrid_coords((0, 0), ws)
    coords_a = _meshgrid_coords((0, 0), aws)
    max_h = aws[1] + ws[1] - 1
    if window_to_anchor:
        c1, c2, off = coords, coords_a, [w - 1 for w in aws]
    else:
        c1, c2, off = coords_a, coords, [w - 1 for w in ws]
    c = (c1[:, :, None] - c2[:, None, :]).permute(1, 2, 0).contiguous()
    c[:, :, 0] += off[0]
    c[:, :, 1] += off[1]
    c[:, :, 0] *= max_h
    return c.sum(-1)


def table_index_mask(x_size, window_size, stripe_size, stripe_groups, df, pws=(0, 0), pss=(0, 0)):
    """All derived tensors for a feature map of x_size (the authors' GRL.set_table_index_mask), on the CPU."""
    ss, sss = stripe_info(stripe_size, stripe_groups, True, x_size)
    shift_w = [w // 2 for w in window_size]
    return {
        "table_w": relative_coords_table(window_size, pws),
        "table_sh": relative_coords_table(ss, pss, df),
        "table_sv": relative_coords_table(ss[::-1], pss, df),
        "index_w": relative_position_index(window_size),
        "index_sh_a2w": relative_position_index(ss, df, False),
        "index_sh_w2a": relative_position_index(ss, df, True),
        "index_sv_a2w": relative_position_index(ss[::-1], df, False),
        "index_sv_w2a": relative_position_index(ss[::-1], df, True),
        "mask_w": calculate_mask(x_size, window_size, shift_w),
        "mask_sh_a2w": calculate_mask_all(x_size, ss, sss, df, False),
        "mask_sh_w2a": calculate_mask_all(x_size, ss, sss, df, True),
        "mask_sv_a2w": calculate_mask_all(x_size, ss[::-1], sss[::-1], df, False),
        "mask_sv_w2a": calculate_mask_all(x_size, ss[::-1], sss[::-1], df, True),
    }
