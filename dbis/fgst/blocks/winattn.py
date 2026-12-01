"""dbisf: the window attention of FGSW_MSA as one Triton kernel. For every 3x3 window and head: the 9 queries of the
frame attend to the 27 keys of the three key frames (the same window), softmax(q k^T * scale + static_a) v. The kernel
reads q, k and v where the convolutions wrote them (n, channels, h, w) and writes the output in the same layout, so the
window rearrangements of the authors' code are never materialised. Scores and softmax in float32."""
import torch
import triton
import triton.language as tl

BW = 7            # windows per program along x: 63 of 64 query rows, 189 of 256 key rows used


@triton.jit
def _win_attn(q_ptr, kv_ptr, bias_ptr, o_ptr, H, W, NWX, scale,
              C: tl.constexpr, D: tl.constexpr, BWC: tl.constexpr, NQ: tl.constexpr, NK: tl.constexpr):
    pid_x = tl.program_id(0)
    wy = tl.program_id(1)
    hd = tl.program_id(2)
    HW = H * W
    d = tl.arange(0, D)
    tq = tl.arange(0, NQ)
    bq = tq // 9
    pq = tq % 9
    wxq = pid_x * BWC + bq
    mq = (bq < BWC) & (wxq < NWX)
    pix_q = (wy * 3 + pq // 3) * W + wxq * 3 + pq % 3
    q = tl.load(q_ptr + (hd * D + d)[None, :] * HW + pix_q[:, None], mask=mq[:, None], other=0.0)
    tk = tl.arange(0, NK)
    bk = tk // 27
    rk = tk % 27
    fk = rk // 9
    pk = rk % 9
    wxk = pid_x * BWC + bk
    mk = (bk < BWC) & (wxk < NWX)
    base_k = fk * (2 * C * HW) + (wy * 3 + pk // 3) * W + wxk * 3 + pk % 3
    k = tl.load(kv_ptr + base_k[:, None] + (hd * D + d)[None, :] * HW, mask=mk[:, None], other=0.0)
    v = tl.load(kv_ptr + base_k[:, None] + (C + hd * D + d)[None, :] * HW, mask=mk[:, None], other=0.0)
    s = tl.dot(q, tl.trans(k)) * scale
    same = (bq[:, None] == bk[None, :]) & mk[None, :] & mq[:, None]
    b = tl.load(bias_ptr + hd * 243 + pq[:, None] * 27 + rk[None, :], mask=same, other=0.0)
    s = tl.where(same, s + b, float("-inf"))
    m = tl.max(s, 1)
    m = tl.where(mq, m, 0.0)
    p = tl.exp(s - m[:, None])
    p = p / tl.maximum(tl.sum(p, 1), 1e-30)[:, None]
    o = tl.dot(p.to(v.dtype), v)
    tl.store(o_ptr + (hd * D + d)[None, :] * HW + pix_q[:, None], o.to(o_ptr.dtype.element_ty), mask=mq[:, None])


def window_attention(q, kv, bias, scale, heads):
    """q (1, C, h, w), kv (3, 2C, h, w) (k then v channels), bias (heads, 9, 27) float32 -> (1, C, h, w) in q's dtype;
    C = heads * 32, h and w multiples of 3."""
    _, c, h, w = q.shape
    q, kv = q.contiguous(), kv.to(q.dtype).contiguous()
    o = torch.empty_like(q)
    nwx = w // 3
    grid = (triton.cdiv(nwx, BW), h // 3, heads)
    _win_attn[grid](q, kv, bias.contiguous(), o, h, w, nwx, scale, C=c, D=c // heads, BWC=BW, NQ=64, NK=256,
                    num_warps=8)
    return o
