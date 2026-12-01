"""dbisf: multi-scale deformable attention sampling as one Triton kernel (the authors' CUDA op of Deformable DETR, and
blocks/msda.py's grid_sample formulation, compute the same sum): for every query, head, level and point a bilinear sample
of the head's value channels (zeros outside, the pixel grid of grid_sample with align_corners=False), weighted by the
attention weight and summed over levels and points. All levels have the same (H, W) in STDAN and STDANet++.
The value is read in its own dtype (float16 under autocast: the same numbers the authors' op gets after its cast to
float32), locations and weights in float32, the sum in float32; the result has the value's dtype, as the op's cast back.
The kernel is opaque to torch.compile (torch.library custom op), so the compiled blocks around it keep one graph."""
import torch
import triton
import triton.language as tl


@triton.jit
def _msda_fwd(V, LOC, ATT, OUT, Lq, H, W, M: tl.constexpr, D: tl.constexpr, DP: tl.constexpr, L: tl.constexpr,
              P: tl.constexpr, BQ: tl.constexpr):
    pq = tl.program_id(0)
    m = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    q = pq * BQ + tl.arange(0, BQ)
    qm = q < Lq
    d = tl.arange(0, DP)
    dm = d < D
    hw = H * W
    vbase = V + n * (L * hw * M * D) + m * D
    row = n * Lq + q.to(tl.int64)
    lbase = (row * M + m) * (L * P)
    wf = W.to(tl.float32)
    hf = H.to(tl.float32)
    acc = tl.zeros((BQ, DP), dtype=tl.float32)
    for l in tl.static_range(L):
        lv = vbase + l * hw * (M * D)
        for p in range(P):
            idx = lbase + l * P + p
            lx = tl.load(LOC + idx * 2, mask=qm, other=0.0).to(tl.float32)
            ly = tl.load(LOC + idx * 2 + 1, mask=qm, other=0.0).to(tl.float32)
            a = tl.load(ATT + idx, mask=qm, other=0.0).to(tl.float32)
            x = lx * wf - 0.5
            y = ly * hf - 0.5
            inside = qm & (x > -1.0) & (x < wf) & (y > -1.0) & (y < hf)
            x0f = tl.floor(x)
            y0f = tl.floor(y)
            fx = x - x0f
            fy = y - y0f
            x0 = tl.where(inside, x0f, 0.0).to(tl.int32)
            y0 = tl.where(inside, y0f, 0.0).to(tl.int32)
            x1 = x0 + 1
            y1 = y0 + 1
            vx0 = x0 >= 0
            vx1 = x1 < W
            vy0 = y0 >= 0
            vy1 = y1 < H
            m00 = inside & vy0 & vx0
            m01 = inside & vy0 & vx1
            m10 = inside & vy1 & vx0
            m11 = inside & vy1 & vx1
            w00 = (1 - fy) * (1 - fx) * a
            w01 = (1 - fy) * fx * a
            w10 = fy * (1 - fx) * a
            w11 = fy * fx * a
            o00 = (y0 * W + x0).to(tl.int64) * (M * D)
            v = tl.load(lv + o00[:, None] + d[None, :], mask=m00[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += w00[:, None] * v
            v = tl.load(lv + (o00 + M * D)[:, None] + d[None, :], mask=m01[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += w01[:, None] * v
            o10 = o00 + W * (M * D)
            v = tl.load(lv + o10[:, None] + d[None, :], mask=m10[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += w10[:, None] * v
            v = tl.load(lv + (o10 + M * D)[:, None] + d[None, :], mask=m11[:, None] & dm[None, :], other=0.0).to(tl.float32)
            acc += w11[:, None] * v
    optr = OUT + (row * M + m)[:, None] * D + d[None, :]
    tl.store(optr, acc.to(OUT.dtype.element_ty), mask=qm[:, None] & dm[None, :])


@torch.library.custom_op("dbisf_stdan::msda", mutates_args=())
def _msda(value: torch.Tensor, loc: torch.Tensor, att: torch.Tensor, h: int, w: int) -> torch.Tensor:
    n, s, m, d = value.shape
    _, lq, _, lv, p, _ = loc.shape
    out = torch.empty(n, lq, m * d, device=value.device, dtype=value.dtype)
    bq = 64
    _msda_fwd[(triton.cdiv(lq, bq), m, n)](value, loc, att, out, lq, h, w, M=m, D=d, DP=triton.next_power_of_2(d),
                                           L=lv, P=p, BQ=bq, num_warps=4)
    return out


@_msda.register_fake
def _(value, loc, att, h, w):
    n, s, m, d = value.shape
    return value.new_empty(n, loc.shape[1], m * d)


def ms_deform_attn_fast(value, spatial_shapes, sampling_locations, attention_weights):
    """The call of blocks/msda.ms_deform_attn: value (N, S, M, D), spatial_shapes [(H, W)] * L (all equal),
    sampling_locations (N, Lq, M, L, P, 2) in [0, 1], attention_weights (N, Lq, M, L, P) -> (N, Lq, M * D)."""
    (h, w), = set(tuple(int(v) for v in s) for s in spatial_shapes)
    if value.dtype not in (torch.float16, torch.float32):
        value = value.float()
    return _msda(value.contiguous(), sampling_locations.float().contiguous(), attention_weights.float().contiguous(),
                 h, w)
