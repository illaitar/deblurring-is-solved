"""dbisf: neighborhood attention 2D as one gather per pass (no Python loop over the K x K offsets).

The key, value and bias indices of every query are the same as in neighborhood.na_index (NATTEN 0.14.6 window-start
rules with dilation); they are built once per (H, W, K, dilation, device) and kept in _CACHE (prepare() fills it before
a compiled call, so the compiled graph only reads them). Under torch.compile the gathers k[:, :, idx] and v[:, :, idx]
fuse into the reductions (indirect loads), so the (B, heads, N, K*K, head_dim) tensors are never stored. In eager the
queries are processed in chunks of `chunk` to bound the memory. Logits, softmax and the weighted sum in float32."""
import torch

from .neighborhood import na_index

_CACHE = {}


def flat_index(H, W, K, d, device):
    """(idx, bidx), each (H*W, K*K) int64: the flat key index (row * W + col) and the flat rpb index
    (row_off * (2K - 1) + col_off) of every query and window position, in the order a * K + b of na2d."""
    key = (H, W, K, d, str(device))
    r = _CACHE.get(key)
    if r is None:
        ky, by = na_index(H, K, d, device)
        kx, bx = na_index(W, K, d, device)
        idx = (ky[:, None, :, None] * W + kx[None, :, None, :]).reshape(H * W, K * K).contiguous()
        bidx = (by[:, None, :, None] * (2 * K - 1) + bx[None, :, None, :]).reshape(H * W, K * K).contiguous()
        r = _CACHE[key] = (idx, bidx)
    return r


def tables(H, W, K, d, device):
    """(ky, kx, by, bx) int32 for the Triton kernel (na_triton.py): key row / column and bias row / column offsets."""
    key = ("t", H, W, K, d, str(device))
    r = _CACHE.get(key)
    if r is None:
        ky, by = na_index(H, K, d, device)
        kx, bx = na_index(W, K, d, device)
        r = _CACHE[key] = tuple(t.int().contiguous() for t in (ky, kx, by, bx))
    return r


def na2d_fused(qkv, rpb, K, d, H, W, heads, scale):
    """The Triton kernel: qkv (B, H*W, 3C) of the qkv Linear -> (B, H*W, C) in qkv's dtype."""
    from .na_triton import na2d_qkv
    ky, kx, by, bx = tables(H, W, K, d, qkv.device)
    return na2d_qkv(qkv, ky, kx, by, bx, rpb.float(), H, W, heads, scale)


def _na_part(q, k, v, rpbf, idx, bidx):
    logits = (q.unsqueeze(3).float() * k[:, :, idx].float()).sum(-1) + rpbf[:, bidx]
    attn = logits.softmax(-1)
    return (attn.unsqueeze(-1) * v[:, :, idx].float()).sum(-2)


def na2d_flat(q, k, v, rpb, K, d, H, W, chunk=None):
    """q, k, v: (B, heads, H*W, hd), q already scaled; rpb (heads, 2K-1, 2K-1). -> (B, heads, H*W, hd) float32."""
    idx, bidx = flat_index(H, W, K, d, q.device)
    rpbf = rpb.flatten(1).float()
    N = H * W
    if chunk is None or torch.compiler.is_compiling() or N <= chunk:
        return _na_part(q, k, v, rpbf, idx, bidx)
    out = q.new_empty(q.shape, dtype=torch.float32)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        out[:, :, s:e] = _na_part(q[:, :, s:e], k, v, rpbf, idx[s:e], bidx[s:e])
    return out
