"""Nested S-shaped Scanning (NSS) of MaIR (realDenoising/basicsr/models/archs/shift_scanf_util.py): the scan order of
the four sequences and its inverse, and the gather / scatter of a feature map along them. Only shift_len = 0 is ported
(every VSSBlock of the released MaIRUNet has shift_size 0, so the shifted ids are never used)."""
import torch


def _sscan(inp, s):
    """shift_scanf_util.sscan with shift_len = 0 on an index map (B, C, H, W); returns (B, C, H * W). The authors'
    per-row loop over the return lines is done with one reshape (same permutation)."""
    B, C, H, W = inp.shape
    inp = inp.clone()
    for i in range(1, W // s + 1, 2):                    # every second stripe of width s runs bottom-up
        inp[:, :, :, i * s:(i + 1) * s] = inp[:, :, :, i * s:(i + 1) * s].flip(dims=[-2])
    nw = W // s
    if H >= 2 and nw:                                    # odd rows run right-to-left inside each full stripe
        odd = inp[:, :, 1:2 * (H // 2):2, :nw * s]
        inp[:, :, 1:2 * (H // 2):2, :nw * s] = odd.reshape(B, C, -1, nw, s).flip(dims=[-1]).reshape(odd.shape)
    r = W % s
    if r:
        last = inp[:, :, :, W - r:].clone()
        last[:, :, 1::2, :] = last[:, :, 1::2, :].flip(dims=[-1])
        last = last.reshape(B, C, -1)
        rest = inp[:, :, :, :W - r]
    else:
        rest = inp
    flat = rest.reshape(B, C, H, nw, s).permute(0, 1, 3, 2, 4).reshape(B, C, -1)   # "b c h (d2 w) -> (b c d2) h w"
    if r:
        flat = torch.cat((flat, last), dim=-1)
    return flat


def nss_ids(h, w, scan_len):
    """mair_ids_generate((1, 1, h, w), scan_len): scan ids (4, 1, L) and inverse ids (4, 1, L), int64 on the CPU."""
    L = h * w
    idx = torch.arange(L).reshape(1, 1, h, w)
    cat = torch.cat((idx, torch.flip(idx, dims=[-1, -2])), dim=1)
    line1 = _sscan(cat, scan_len)
    line2 = _sscan(cat.transpose(-1, -2).contiguous(), scan_len)
    xs = torch.stack([line1.reshape(1, 2, -1, L), line2.reshape(1, 2, -1, L)], dim=1).reshape(1, 4, -1, L)[0]
    return xs, torch.argsort(xs, dim=-1)


def nss_scan(x, ids, K=4):
    """mair_ids_scan: x (B, C, H, W) -> (B, K, C * L) along the K scan orders."""
    B, C, H, W = x.shape
    L = H * W
    ids = ids.reshape(K, L)
    v = x.reshape(B, 1, C, -1)
    return torch.cat([torch.index_select(v, -1, ids[k]) for k in range(K)], dim=1).reshape(B, K, -1)


def nss_inverse(y, inv, shape):
    """mair_ids_inverse with shape: y (B, K, C, L) -> (B, K * C, H, W)."""
    B, K, _, L = y.shape
    inv = inv.reshape(K, L)
    _, _, H, W = shape
    return torch.cat([torch.index_select(y[:, k, :], -1, inv[k]).reshape(B, -1, H, W) for k in range(K)], dim=1)
