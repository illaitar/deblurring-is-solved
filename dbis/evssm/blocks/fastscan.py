"""dbisf-EVSSM: the selective scan as Triton kernels, channels last, the dt projection fused in.

    y[b, t, d] = sum_n C[b, t, n] h[b, t, d, n] + D[d] u[b, t, d]
    h[b, t, d, n] = exp(delta A[d, n]) h[b, t-1, d, n] + delta B[b, t, n] u[b, t, d]
    delta = softplus(sum_r dt[b, t, r] W[d, r] + bias[d])          (SS2D's dt projection)

Layout: u (b, L, D), xd (b, L, R + 2N) = [dt | B | C] (x_dbl of SS2D after its conv), y (b, L, D): no transposes.
The sequence is cut into chunks of CH steps, one program per (window, BD channels, chunk): pass 1 walks its chunk
from a zero state and keeps the end state and the delta sum, a small kernel carries the states across chunks, pass 2
walks every chunk again from its carried state and writes y. Inside a chunk the recurrence runs step by step with the
state (BD, N) in registers and the next step's inputs fetched ahead. All in float32 as the mamba_ssm kernel the
authors call (inputs float16). Sweep on A100 (test_seq.py, real inputs): 3.4 / 1.7 / 1.2 ms per call at levels 1/2/3
vs 5.3 / 2.0 / 1.1 ms for mamba_ssm. Without Triton (CPU) the plain chunked scan of scan.py is used."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:                                   # pragma: no cover
    triton = None


if triton is not None:
    @triton.jit
    def _seq_kernel(u_ptr, xd_ptr, w_ptr, bias_ptr, a_ptr, dsk_ptr, y_ptr, hend_ptr, ssum_ptr, hin_ptr,
                    L, D, CH, NC, s_ub, s_ul, s_xb, s_xl, s_yb, s_yl,
                    R: tl.constexpr, RP: tl.constexpr, N: tl.constexpr, BD: tl.constexpr, PASS: tl.constexpr):
        pid = tl.program_id(0)
        c = tl.program_id(1)
        nd = tl.cdiv(D, BD)
        b = pid // nd
        db = pid % nd
        od = db * BD + tl.arange(0, BD)
        on = tl.arange(0, N)
        orr = tl.arange(0, RP)
        md = od < D
        mr = orr < R
        A = tl.load(a_ptr + od[:, None] * N + on[None, :], mask=md[:, None], other=0.0)
        Wt = tl.load(w_ptr + od[:, None] * R + orr[None, :], mask=md[:, None] & mr[None, :], other=0.0)  # (BD, RP)
        bias = tl.load(bias_ptr + od, mask=md, other=0.0)
        dsk = tl.load(dsk_ptr + od, mask=md, other=0.0)
        h = tl.zeros((BD, N), dtype=tl.float32)
        if PASS == 2:                                       # the carried start state, 0 for chunk 0
            h = tl.load(hin_ptr + ((b * NC + c) * D + od[:, None]) * N + on[None, :], mask=md[:, None], other=0.0)
        ssum = tl.zeros((BD,), dtype=tl.float32)
        t0 = c * CH
        t_end = tl.minimum(t0 + CH, L)
        ub = u_ptr + b * s_ub + od
        xb = xd_ptr + b * s_xb
        yb = y_ptr + b * s_yb + od
        u = tl.load(ub + t0 * s_ul, mask=md, other=0.0).to(tl.float32)
        dt = tl.load(xb + t0 * s_xl + orr, mask=mr, other=0.0).to(tl.float32)
        Bv = tl.load(xb + t0 * s_xl + R + on).to(tl.float32)
        Cv = tl.load(xb + t0 * s_xl + R + N + on).to(tl.float32)
        for t in range(t0, t_end):
            tn = tl.minimum(t + 1, L - 1)                   # prefetch the next step
            u_n = tl.load(ub + tn * s_ul, mask=md, other=0.0).to(tl.float32)
            dt_n = tl.load(xb + tn * s_xl + orr, mask=mr, other=0.0).to(tl.float32)
            B_n = tl.load(xb + tn * s_xl + R + on).to(tl.float32)
            dl = tl.sum(Wt * dt[None, :], axis=1) + bias
            dl = tl.where(dl <= 20.0, tl.log(1.0 + tl.exp(dl)), dl)       # softplus as the kernel
            h = tl.exp(dl[:, None] * A) * h + (dl * u)[:, None] * Bv[None, :]
            if PASS == 1:
                ssum += dl
            else:
                C_n = tl.load(xb + tn * s_xl + R + N + on).to(tl.float32)
                y = tl.sum(h * Cv[None, :], axis=1) + dsk * u
                tl.store(yb + t * s_yl, y.to(y_ptr.dtype.element_ty), mask=md)
                Cv = C_n
            u, dt, Bv = u_n, dt_n, B_n
        if PASS == 1:
            tl.store(hend_ptr + ((b * NC + c) * D + od[:, None]) * N + on[None, :], h, mask=md[:, None])
            tl.store(ssum_ptr + (b * NC + c) * D + od, ssum, mask=md)

    @triton.jit
    def _carry_kernel(a_ptr, hend_ptr, ssum_ptr, hin_ptr, D, NC, N: tl.constexpr, BD: tl.constexpr):
        pid = tl.program_id(0)
        nd = tl.cdiv(D, BD)
        b = pid // nd
        od = (pid % nd) * BD + tl.arange(0, BD)
        on = tl.arange(0, N)
        md = od < D
        A = tl.load(a_ptr + od[:, None] * N + on[None, :], mask=md[:, None], other=0.0)
        h = tl.zeros((BD, N), dtype=tl.float32)
        for c in range(0, NC):
            off = ((b * NC + c) * D + od[:, None]) * N + on[None, :]
            tl.store(hin_ptr + off, h, mask=md[:, None])
            s = tl.load(ssum_ptr + (b * NC + c) * D + od, mask=md, other=0.0)
            h = tl.exp(A * s[:, None]) * h + tl.load(hend_ptr + off, mask=md[:, None], other=0.0)


def _plan(L, D):
    """(BD, CH) from the sweep: long sequences (level 1, 384 windows) 32 x 512, level 2 32 x 256, level 3 64 x 128."""
    return (64 if D >= 384 else 32), (512 if L >= 65536 else 256 if L >= 16384 else 128)


def scan_triton(u, xd, w, bias, A, Dskip, R: int, N: int, out_dtype=torch.float16, BD=None, CH=None):
    """u (b, L, D), xd (b, L, R + 2N), last dims contiguous; w (D, R), bias (D,), A (D, N) (= -exp(A_log)),
    Dskip (D,) float32 -> y (b, L, D) out_dtype."""
    b, L, D = u.shape
    assert u.stride(2) == 1 and xd.stride(2) == 1
    pb, pc = _plan(L, D)
    BD, CH = BD or pb, CH or pc
    nd, nc = -(-D // BD), -(-L // CH)
    f32 = dict(device=u.device, dtype=torch.float32)
    y = torch.empty(b, L, D, device=u.device, dtype=out_dtype)
    hend, ssum = torch.empty(b, nc, D, N, **f32), torch.empty(b, nc, D, **f32)
    hin = torch.empty(b, nc, D, N, **f32) if nc > 1 else torch.zeros(b, 1, D, N, **f32)
    args = (u, xd, w, bias, A, Dskip, y, hend, ssum, hin, L, D, CH, nc, u.stride(0), u.stride(1), xd.stride(0),
            xd.stride(1), y.stride(0), y.stride(1))
    RP = triton.next_power_of_2(R)
    if nc > 1:
        _seq_kernel[(b * nd, nc)](*args, R=R, RP=RP, N=N, BD=BD, PASS=1, num_warps=1)
        _carry_kernel[(b * nd,)](A, hend, ssum, hin, D, nc, N=N, BD=BD, num_warps=1)
    _seq_kernel[(b * nd, nc)](*args, R=R, RP=RP, N=N, BD=BD, PASS=2, num_warps=1)
    return y


def scan_reference(u, xd, w, bias, A, Dskip, R: int, N: int, out_dtype=torch.float16):
    """The same function with the plain PyTorch scan of scan.py (CPU, or no Triton)."""
    from .scan import selective_scan
    with torch.autocast(u.device.type, enabled=False):
        dt = xd[..., :R].float() @ w.t()
        y = selective_scan(u.transpose(1, 2), dt.transpose(1, 2), A, xd[..., R:R + N].transpose(1, 2)[:, None],
                           xd[..., R + N:].transpose(1, 2)[:, None], Dskip, bias)
    return y.transpose(1, 2).to(out_dtype).contiguous()


@torch.library.custom_op("dbis_evssm::scan", mutates_args=())
def scan_op(u: torch.Tensor, xd: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, A: torch.Tensor,
            Dskip: torch.Tensor, R: int, N: int, half_out: bool) -> torch.Tensor:
    dt = torch.float16 if half_out else torch.float32
    if triton is not None and u.is_cuda:
        return scan_triton(u.contiguous(), xd.contiguous(), w, bias, A, Dskip, R, N, dt)
    return scan_reference(u, xd, w, bias, A, Dskip, R, N, dt)


@scan_op.register_fake
def _(u, xd, w, bias, A, Dskip, R, N, half_out):
    return u.new_empty(u.shape, dtype=torch.float16 if half_out else torch.float32)
