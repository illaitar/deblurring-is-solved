"""dbisf: fused neighborhood attention 2D in Triton (inference only): logits, relative position bias, softmax (online,
float32) and the weighted sum of the values in one kernel, one program per BLOCK queries of one image row and head.
It reads q, k, v straight from the qkv projection (B, H*W, 3 * C: q, k, v, each heads x head_dim, as the authors'
reshape; any strides, so whatever layout torch.compile gives the Linear's output) and writes (B, H*W, C), so no
permute or copy surrounds it. The key rows and columns come from the tables of
neighborhood.na_index (NATTEN 0.14.6 rules), so the result equals the loop of neighborhood.na2d up to float rounding.
Registered as the custom op dbis_deblurdinat::na2d_qkv so torch.compile keeps it as one call."""
import torch
import triton
import triton.language as tl

CFG = {"BLOCK": 64, "num_warps": 4, "HB": 1}   # queries per program (along a row), warps, heads per program
                                                # (HB 0: all heads of the layer)


@triton.jit
def _na2d_kernel(qkv_ptr, o_ptr, ky_ptr, kx_ptr, by_ptr, bx_ptr, rpb_ptr, H, W, scale, s_b, s_n, s_c,
                 NH: tl.constexpr, K: tl.constexpr, HD: tl.constexpr, HB: tl.constexpr, BLOCK: tl.constexpr):
    """One program: BLOCK queries of row y, heads hb * HB ... hb * HB + HB - 1 (they share the key positions)."""
    pid_x = tl.program_id(0)
    y = tl.program_id(1)
    pz = tl.program_id(2)
    b = pz // (NH // HB)
    head0 = (pz % (NH // HB)) * HB
    C: tl.constexpr = NH * HD
    xs = pid_x * BLOCK + tl.arange(0, BLOCK)
    mx = xs < W
    hh = tl.arange(0, HB)
    d = tl.arange(0, HD)
    N = H * W
    ch = (head0 + hh[None, :, None]) * HD + d[None, None, :]                      # [1, HB, HD]
    src = qkv_ptr + b.to(tl.int64) * s_b + ch * s_c
    m3 = mx[:, None, None]
    q = tl.load(src + (y * W + xs)[:, None, None] * s_n, mask=m3, other=0.0).to(tl.float32) * scale
    m = tl.full([BLOCK, HB], -float("inf"), tl.float32)
    l = tl.zeros([BLOCK, HB], tl.float32)
    acc = tl.zeros([BLOCK, HB, HD], tl.float32)
    P: tl.constexpr = 2 * K - 1
    rp = rpb_ptr + (head0 + hh[None, :]) * (P * P)                                 # [1, HB]
    for a in tl.static_range(K):
        ky = tl.load(ky_ptr + y * K + a)
        by = tl.load(by_ptr + y * K + a)
        for bb in tl.static_range(K):
            kx = tl.load(kx_ptr + xs * K + bb, mask=mx, other=0)
            bx = tl.load(bx_ptr + xs * K + bb, mask=mx, other=0)
            row = src + (ky * W + kx)[:, None, None] * s_n
            kk = tl.load(row + C * s_c, mask=m3, other=0.0).to(tl.float32)
            s = tl.sum(q * kk, 2) + tl.load(rp + (by * P + bx)[:, None], mask=mx[:, None], other=0.0)
            mn = tl.maximum(m, s)
            alpha = tl.exp(m - mn)
            p = tl.exp(s - mn)
            vv = tl.load(row + 2 * C * s_c, mask=m3, other=0.0).to(tl.float32)
            acc = acc * alpha[:, :, None] + p[:, :, None] * vv
            l = l * alpha + p
            m = mn
    out = acc / l[:, :, None]
    dst = o_ptr + b.to(tl.int64) * N * C + (y * W + xs)[:, None, None] * C + ch
    tl.store(dst, out.to(o_ptr.dtype.element_ty), mask=m3)


@torch.library.custom_op("dbis_deblurdinat::na2d_qkv", mutates_args=())
def na2d_qkv(qkv: torch.Tensor, ky: torch.Tensor, kx: torch.Tensor, by: torch.Tensor, bx: torch.Tensor,
             rpb: torch.Tensor, H: int, W: int, heads: int, scale: float) -> torch.Tensor:
    """qkv (B, H*W, 3C) from the qkv Linear; ky, by (H, K), kx, bx (W, K) int32; rpb (heads, 2K-1, 2K-1) float32
    -> (B, H*W, C) in qkv's dtype."""
    B, N, C3 = qkv.shape
    C = C3 // 3
    K = ky.shape[1]
    o = qkv.new_empty(B, N, C)                      # qkv read with its own strides (no copy)
    hb = min(CFG["HB"] or heads, heads)
    grid = (triton.cdiv(W, CFG["BLOCK"]), H, B * (heads // hb))
    _na2d_kernel[grid](qkv, o, ky, kx, by, bx, rpb.contiguous(), H, W, scale, *qkv.stride(), NH=heads, K=K, HD=C // heads,
                       HB=hb, BLOCK=CFG["BLOCK"], num_warps=CFG["num_warps"])
    return o


@na2d_qkv.register_fake
def _(qkv, ky, kx, by, bx, rpb, H, W, heads, scale):
    B, N, C3 = qkv.shape
    return qkv.new_empty(B, N, C3 // 3)
