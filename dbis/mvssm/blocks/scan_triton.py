"""The selective scan of MVSSM as one Triton kernel (dbisf): h_l = exp(dt_l A) h_{l-1} + dt_l B_l u_l,
y_l = C_l h_l + D u_l, dt = softplus(W_dt dts_l + dt_bias), in float32 inside (u may be float16).

One launch runs several SS2D modules at once: sequence s uses parameter set s // per_set (MSS2D1 and MSS2D2 of a block
on their two scan orders). Every program owns BD channels of one sequence and walks it in blocks of BL positions: an
associative scan inside the block (Triton), the state of the previous block carried in registers. The projection
dt = W_dt dts is made inside the kernel (dts has dt_rank rows), so the (d, L) map of dt is never written. The same
recurrence as mamba-ssm's CUDA kernel and ss2d.selective_scan of dbis; only the rounding order differs."""
import torch
import triton
import triton.language as tl


@triton.jit
def _comb(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _scan_kernel(u_ptr, x_ptr, W_ptr, A_ptr, D_ptr, bias_ptr, y_ptr, v_ptr, L, DM, PER_SET, OUT_SCALE,
                 s_ub, s_ud, s_xb, s_xr, s_yb, s_yd,
                 R: tl.constexpr, RP: tl.constexpr, N: tl.constexpr, BD: tl.constexpr, BL: tl.constexpr):
    pb = tl.program_id(0)
    pd = tl.program_id(1)
    ps = pb // PER_SET
    offd = pd * BD + tl.arange(0, BD)
    offn = tl.arange(0, N)
    offr = tl.arange(0, RP)
    dm = offd < DM
    A = tl.load(A_ptr + ps * DM * N + offd[:, None] * N + offn[None, :], mask=dm[:, None], other=0.0)     # (BD, N)
    bias = tl.load(bias_ptr + ps * DM + offd, mask=dm, other=0.0)
    Dv = tl.load(D_ptr + ps * DM + offd, mask=dm, other=0.0)
    Wd = tl.load(W_ptr + ps * DM * R + offd[:, None] * R + offr[None, :],
                 mask=dm[:, None] & (offr[None, :] < R), other=0.0)                                      # (BD, RP)
    carry = tl.zeros((BD, N), dtype=tl.float32)
    last = (tl.arange(0, BL) == BL - 1)[None, None, :]
    xb = x_ptr + pb * s_xb
    run = tl.load(v_ptr + pb)                     # 0: a sequence whose output is not used (no flow sector)
    for l0 in range(0, L * run, BL):
        offl = l0 + tl.arange(0, BL)
        lm = offl < L
        m2 = dm[:, None] & lm[None, :]
        u = tl.load(u_ptr + pb * s_ub + offd[:, None] * s_ud + offl[None, :], mask=m2, other=0.0).to(tl.float32)
        dts = tl.load(xb + offr[:, None] * s_xr + offl[None, :], mask=(offr[:, None] < R) & lm[None, :],
                      other=0.0).to(tl.float32)                                                              # (RP, BL)
        dl = tl.sum(Wd[:, :, None] * dts[None, :, :], axis=1) + bias[:, None]                                # (BD, BL)
        dt = tl.where(dl > 20.0, dl, tl.log(1.0 + tl.exp(tl.minimum(dl, 20.0))))
        Bv = tl.load(xb + (R + offn[:, None]) * s_xr + offl[None, :], mask=lm[None, :], other=0.0).to(tl.float32)
        Cv = tl.load(xb + (R + N + offn[:, None]) * s_xr + offl[None, :], mask=lm[None, :], other=0.0).to(tl.float32)
        a = tl.exp(dt[:, None, :] * A[:, :, None])                                                           # (BD, N, BL)
        bx = (dt * u)[:, None, :] * Bv[None, :, :]
        lm3 = lm[None, None, :]
        a = tl.where(lm3, a, 1.0)
        bx = tl.where(lm3, bx, 0.0)
        acum, h = tl.associative_scan((a, bx), axis=2, combine_fn=_comb)
        h = h + acum * carry[:, :, None]
        y = tl.sum(h * Cv[None, :, :], axis=1) + Dv[:, None] * u
        tl.store(y_ptr + pb * s_yb + offd[:, None] * s_yd + offl[None, :], (y * OUT_SCALE).to(y_ptr.dtype.element_ty), mask=m2)
        carry = tl.sum(tl.where(last, h, 0.0), axis=2)


def selective_scan_sets(u, x, W, A, D, bias, out_dtype=None, out_scale=1.0, run=None, BD=2, BL=512, num_warps=4):
    """u (S, d, L) (L contiguous), x (S, r + 2n, L) (dts, B, C rows; L contiguous); parameters stacked over the K sets:
    W (K, d, r), A (K, d, n) (= -exp(A_log)), D (K, d), bias (K, d); sequence s uses set s // (S // K).
    run (S,) int: 0 skips a sequence (its y is left unwritten).
    -> y * out_scale (S, d, L) in out_dtype (default u.dtype; out_scale a power of two keeps float16 in range)."""
    S, d, L = u.shape
    K, _, r = W.shape
    n = A.shape[-1]
    assert S % K == 0 and x.shape[1] == r + 2 * n
    u = u if u.stride(-1) == 1 else u.contiguous()
    x = x if x.stride(-1) == 1 else x.contiguous()
    W, A, D, bias = (t.float().contiguous() for t in (W, A, D, bias))
    y = torch.empty((S, d, L), device=u.device, dtype=out_dtype or u.dtype)
    if run is None:
        run = torch.ones(S, device=u.device, dtype=torch.int32)
    grid = (S, triton.cdiv(d, BD))
    _scan_kernel[grid](u, x, W, A, D, bias, y, run.to(torch.int32).contiguous(), L, d, S // K, float(out_scale),
                       u.stride(0), u.stride(1), x.stride(0), x.stride(1), y.stride(0), y.stride(1),
                       R=r, RP=triton.next_power_of_2(r), N=n, BD=BD, BL=BL, num_warps=num_warps)
    return y
