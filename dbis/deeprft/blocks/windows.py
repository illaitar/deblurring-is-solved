"""The authors' test-time windows (window_partitionx / window_reversex of layers.py, test.py --win_size 256): the
frame is cut into non-overlapping s x s windows; the right and bottom rests are covered by windows aligned to the
right / bottom edge, whose outer part is kept. All windows go through the network in one batch."""
import torch


def _part(x, s):
    B, C, H, W = x.shape
    return x.view(B, C, H // s, s, W // s, s).permute(0, 2, 4, 1, 3, 5).reshape(-1, C, s, s)


def _rev(w, s, H, W):
    C = w.shape[1]
    return w.view(-1, H // s, W // s, C, s, s).permute(0, 3, 1, 4, 2, 5).reshape(-1, C, H, W)


def partition(x, s):
    H, W = x.shape[-2:]
    h, w = s * (H // s), s * (W // s)
    parts = [_part(x[..., :h, :w], s)]
    if w != W:
        parts.append(_part(x[..., :h, -s:], s))
    if h != H:
        parts.append(_part(x[..., -s:, :w], s))
    if h != H and w != W:
        parts.append(x[..., -s:, -s:])
    return torch.cat(parts, 0), [p.shape[0] for p in parts]


def reverse(win, s, H, W, sizes):
    h, w = s * (H // s), s * (W // s)
    chunks = list(torch.split(win, sizes, 0))
    main = _rev(chunks.pop(0), s, h, w)
    res = win.new_zeros(main.shape[0], main.shape[1], H, W)
    res[..., :h, :w] = main
    if w != W:
        res[..., :h, w:] = _rev(chunks.pop(0), s, h, s)[..., w - W:]
    if h != H:
        res[..., h:, :w] = _rev(chunks.pop(0), s, s, w)[..., h - H:, :]
    if h != H and w != W:
        res[..., h:, w:] = chunks.pop(0)[..., h - H:, w - W:]
    return res
