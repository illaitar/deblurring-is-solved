"""dbisf-MemDeblur: the top-k of the memory read-out in one Triton kernel.

top_affinity(s, a, k, ck) returns the k largest entries of the authors' affinity (2 s - a) / sqrt(ck) per query, with s
the product q.k of every query with every memory entry ([B, HW, N]) and a the squared key norms ([B, N], float32): the
values and indices torch.topk(((2 s).float() - a) / sqrt(ck), k) gives (sorted from the largest; among equal values the
larger index first). The affinity is computed in float32 on the fly and never stored: one program per query walks its
row in blocks of BN entries, packs every entry as (order-preserving bits of the float32 affinity << 32 | index) and
keeps a running top-KP (KP = k rounded up to a power of two) with Triton's bitonic tl.topk. torch.topk over the whole
memory (18,000 entries for each of 3,600 queries at 720p) takes about 1.2 ms per read-out. Without CUDA or Triton:
torch.topk."""
import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


CH = 32          # entries per chunk
CB = 64          # chunks per block of the first pass

if triton is not None:
    @triton.jit
    def _key(x, m):
        """float32 -> int64 in [0, 2^32) with the same order; 0 where m is False."""
        bits = x.to(tl.uint32, bitcast=True)
        u = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)
        return tl.where(m, u.to(tl.int64), 0)

    @triton.jit
    def _kth(u, K: tl.constexpr):
        """the K-th largest value of u (1-D, int64 in [0, 2^32)): bit by bit, the largest T with K values >= T."""
        t = tl.sum(u * 0, axis=0)
        for i in tl.static_range(32):
            cand = t + (1 << (31 - i))
            t = tl.where(tl.sum((u >= cand).to(tl.int32), axis=0) >= K, cand, t)
        return t

    @triton.jit
    def _slot(u, t, K: tl.constexpr):
        """output slot of every value: those > t first, then those == t, K for the rest (slots >= K are dropped)."""
        gt = (u > t).to(tl.int32)
        eq = (u == t).to(tl.int32)
        return tl.where(gt != 0, tl.cumsum(gt, axis=0) - 1,
                        tl.where(eq != 0, tl.sum(gt, axis=0) + tl.cumsum(eq, axis=0) - 1, K))

    @triton.jit
    def _topk_chunks(S, A, CM, CID, V, I, N, HW, NC, scale, K: tl.constexpr, KP: tl.constexpr, CH: tl.constexpr,
                     CB: tl.constexpr, NCP: tl.constexpr):
        r = tl.program_id(0)
        b = r // HW
        srow = S + r.to(tl.int64) * N
        arow = A + b.to(tl.int64) * N
        cmrow = CM + r.to(tl.int64) * NCP
        cidrow = CID + r.to(tl.int64) * KP
        # 1. the maximum of every chunk of CH entries
        for c0 in range(0, NC, CB):
            c = c0 + tl.arange(0, CB)
            offs = c[:, None] * CH + tl.arange(0, CH)[None, :]
            m = offs < N
            s = tl.load(srow + offs, mask=m, other=0.0).to(tl.float32)
            a = tl.load(arow + offs, mask=m, other=0.0)
            x = tl.where(m, (2.0 * s - a) / scale, float("-inf"))
            tl.store(cmrow + c, tl.max(x, axis=1), mask=c < NC)
        tl.debug_barrier()
        # 2. the K chunks with the largest maxima (they hold the K largest entries)
        c = tl.arange(0, NCP)
        u = _key(tl.load(cmrow + c, mask=c < NC, other=0.0), c < NC)
        p = _slot(u, _kth(u, K), K)
        tl.store(cidrow + p, c, mask=p < K)
        tl.debug_barrier()
        # 3. the K largest of their K * CH entries
        j = tl.arange(0, KP)
        cid = tl.load(cidrow + j, mask=j < K, other=0)
        offs = tl.reshape(cid[:, None] * CH + tl.arange(0, CH)[None, :], [KP * CH])
        m = tl.reshape(tl.broadcast_to((j < K)[:, None], [KP, CH]), [KP * CH]) & (offs < N)
        s = tl.load(srow + offs, mask=m, other=0.0).to(tl.float32)
        a = tl.load(arow + offs, mask=m, other=0.0)
        x = (2.0 * s - a) / scale
        u = _key(x, m)
        p = _slot(u, _kth(u, K), K)
        o = r.to(tl.int64) * K + p
        tl.store(V + o, x, mask=p < K)
        tl.store(I + o, offs.to(tl.int64), mask=p < K)


def top_affinity(s, a, k, ck):
    """s [B, HW, N] (float16 or float32), a [B, N] float32 -> (values [B, HW, k] float32, indices [B, HW, k] int64)."""
    b, hw, n = s.shape
    scale = math.sqrt(ck)
    if triton is None or not s.is_cuda or n < 2 * k * CH:
        return torch.topk(((2 * s).float() - a.unsqueeze(1)) / scale, k=min(k, n), dim=2)
    s, a = s.contiguous(), a.float().contiguous()
    nc, kp = -(-n // CH), triton.next_power_of_2(k)
    ncp = max(triton.next_power_of_2(nc), 16)
    cm = torch.empty(b * hw, ncp, device=s.device, dtype=torch.float32)
    cid = torch.empty(b * hw, kp, device=s.device, dtype=torch.int32)
    v = torch.empty(b, hw, k, device=s.device, dtype=torch.float32)
    i = torch.empty(b, hw, k, device=s.device, dtype=torch.int64)
    _topk_chunks[(b * hw,)](s, a, cm, cid, v, i, n, hw, nc, scale, K=k, KP=kp, CH=CH, CB=CB, NCP=ncp, num_warps=4)
    return v, i
