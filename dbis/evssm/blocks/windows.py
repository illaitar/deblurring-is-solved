"""The scan windows of the UniMotionDeblur release of EVSSM (window_partitionx / window_reversex(mask=True) of
basicsr/archs/util_win.py in INVOKERer/DeepRFTv3, which its SS2D calls): non-overlapping p x q windows from the top
left, then one strip of windows along the right border and / or the bottom border, moved back to end at the border,
and the bottom-right window. On the way back the strips are added onto the main windows in the fork's order
(corner, right, bottom) and every pixel is divided by the number of windows that cover it."""
import torch


def _split(x, p, q):
    """x [B, C, H, W], H and W multiples of p and q -> [B * H/p * W/q, C, p, q] (windows row by row per image)."""
    B, C, H, W = x.shape
    if (H, W) == (p, q):
        return x
    return x.view(B, C, H // p, p, W // q, q).permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, p, q)


def _merge(win, p, q, H, W):
    """The inverse of _split."""
    C = win.shape[1]
    return win.view(-1, H // p, W // q, C, p, q).permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, C, H, W)


def partition(x, p, q):
    """x [B, C, H, W] -> (windows [N, C, p, q], counts of the main / right / bottom / corner groups)."""
    _, _, H, W = x.shape
    h, w = p * (H // p), q * (W // q)
    parts = [_split(x[:, :, :h, :w], p, q)]
    if w != W:
        parts.append(_split(x[:, :, :h, -q:], p, q))
    if h != H:
        parts.append(_split(x[:, :, -p:, :w], p, q))
    if h != H and w != W:
        parts.append(x[:, :, -p:, -q:])
    return (torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]), [t.shape[0] for t in parts]


def reverse(win, counts, p, q, H, W):
    """windows [N, C, p, q] (from partition of an H x W map) -> [B, C, H, W], overlaps averaged."""
    h, w = p * (H // p), q * (W // q)
    main = _merge(win[:counts[0]], p, q, h, w)
    B, C = main.shape[:2]
    res = torch.zeros(B, C, H, W, dtype=win.dtype, device=win.device)
    res[:, :, :h, :w] = main
    if h == H and w == W:
        return res
    cnt = torch.zeros_like(res)
    cnt[:, :, :h, :w] += 1.0
    s, k, right, down = counts[0], 1, None, None
    if w != W:
        right = _merge(win[s:s + counts[k]], p, q, h, q)
        s, k = s + counts[k], k + 1
    if h != H:
        down = _merge(win[s:s + counts[k]], p, q, p, w)
        s, k = s + counts[k], k + 1
    if h != H and w != W:
        res[:, :, -p:, -q:] += win[s:s + counts[k]]
        cnt[:, :, -p:, -q:] += 1.0
    if right is not None:
        res[:, :, :h, -q:] += right
        cnt[:, :, :h, -q:] += 1.0
    if down is not None:
        res[:, :, -p:, :w] += down
        cnt[:, :, -p:, :w] += 1.0
    return res / cnt
