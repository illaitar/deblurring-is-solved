"""The inner part of Mamba for dbisf-XYScanNet as our own Triton kernel: the selective scan (selective_scan_ref
arithmetic of mamba_ssm with delta_softplus, x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l, y_l = <x_l, C_l> + D u_l) and
the silu(z) gate in one pass over each sequence. All tensors share one layout, a token map [B, H, W, .] scanned along
`axis` (1: along H, the column scans; 2: along W, the row scans) or a batch of sequences [B, L, .] (axis 1), and are
read with their strides, so neither the map nor its projections are permuted:
  xz     in_proj output, 2d channels (z = the last d)
  x_dbl  x_proj output, r + 2n channels (dt rank part, B, C)
  u      silu(causal conv1d(x)), d channels;  dt  the rank-r dt projection (before bias and softplus), d channels
The state (d, n) stays in registers, all arithmetic in float32; y comes out in the dtype and layout of u (contiguous).
Two schedules:
  seq      one time step per iteration, the loads of step l + 1 issued before the arithmetic of step l; one program per
           sequence and 16 channels (many sequences: the row and column scans of Intra_VSSM)
  chunked  T steps per iteration, one associative scan over T; it recomputes u (conv + silu) and dt from xz and x_dbl
           (few sequences: the scans of row and column means of Inter_VSSM, where one sequential program per channel
           block would leave the GPU idle; [B, L, .] only)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _comb(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _scan_seq(u_ptr, dt_ptr, xz_ptr, xd_ptr, y_ptr, A_ptr, D_ptr, bias_ptr, L, d, R, n2,
              su1, su2, sul, sdt1, sdt2, sdtl, sxz1, sxz2, sxzl, sxd1, sxd2, sxdl, sy1, sy2, syl,
              N: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    i1 = pid // n2
    i2 = pid % n2
    pid_d = tl.program_id(1)
    offs_d = pid_d * BD + tl.arange(0, BD)
    md = offs_d < d
    offs_n = tl.arange(0, N)
    A = tl.load(A_ptr + offs_d[:, None] * N + offs_n[None, :], mask=md[:, None], other=0.0) * 1.4426950408889634
    Dv = tl.load(D_ptr + offs_d, mask=md, other=0.0)
    bias = tl.load(bias_ptr + offs_d, mask=md, other=0.0)
    state = tl.zeros((BD, N), dtype=tl.float32)
    ub = u_ptr + i1 * su1 + i2 * su2 + offs_d
    tb = dt_ptr + i1 * sdt1 + i2 * sdt2 + offs_d
    zb = xz_ptr + i1 * sxz1 + i2 * sxz2 + offs_d + d
    bb = xd_ptr + i1 * sxd1 + i2 * sxd2 + R + offs_n
    yb = y_ptr + i1 * sy1 + i2 * sy2 + offs_d
    u = tl.load(ub, mask=md, other=0.0)
    dr = tl.load(tb, mask=md, other=0.0)
    z = tl.load(zb, mask=md, other=0.0)
    Bt = tl.load(bb)
    Ct = tl.load(bb + N)
    for l in range(0, L):
        nl = tl.minimum(l + 1, L - 1)
        u_n = tl.load(ub + nl * sul, mask=md, other=0.0)
        dr_n = tl.load(tb + nl * sdtl, mask=md, other=0.0)
        z_n = tl.load(zb + nl * sxzl, mask=md, other=0.0)
        B_n = tl.load(bb + nl * sxdl)
        C_n = tl.load(bb + nl * sxdl + N)
        uf = u.to(tl.float32)
        df = dr.to(tl.float32) + bias
        dt = tl.where(df <= 20.0, tl.log(1.0 + tl.exp(df)), df)
        state = tl.exp2(dt[:, None] * A) * state + (dt * uf)[:, None] * Bt.to(tl.float32)[None, :]
        y = tl.sum(state * Ct.to(tl.float32)[None, :], axis=1) + Dv * uf
        zf = z.to(tl.float32)
        y = y * (zf / (1.0 + tl.exp(-zf)))
        tl.store(yb + l * syl, y.to(y_ptr.dtype.element_ty), mask=md)
        u = u_n
        dr = dr_n
        z = z_n
        Bt = B_n
        Ct = C_n


@triton.jit
def _scan_chunked(xz_ptr, xd_ptr, y_ptr, cw_ptr, cb_ptr, wdt_ptr, A_ptr, D_ptr, bias_ptr, L, d, R,
                  sxz_b, sxz_l, sxd_b, sxd_l, sy_b, sy_l,
                  N: tl.constexpr, RP: tl.constexpr, BD: tl.constexpr, T: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BD + tl.arange(0, BD)
    md = offs_d < d
    offs_n = tl.arange(0, N)
    offs_r = tl.arange(0, RP)
    mr = offs_r < R
    A = tl.load(A_ptr + offs_d[:, None] * N + offs_n[None, :], mask=md[:, None], other=0.0) * 1.4426950408889634
    Dv = tl.load(D_ptr + offs_d, mask=md, other=0.0)
    bias = tl.load(bias_ptr + offs_d, mask=md, other=0.0)
    cb = tl.load(cb_ptr + offs_d, mask=md, other=0.0)
    w0 = tl.load(cw_ptr + offs_d * 4 + 0, mask=md, other=0.0)
    w1 = tl.load(cw_ptr + offs_d * 4 + 1, mask=md, other=0.0)
    w2 = tl.load(cw_ptr + offs_d * 4 + 2, mask=md, other=0.0)
    w3 = tl.load(cw_ptr + offs_d * 4 + 3, mask=md, other=0.0)
    Wdt = tl.load(wdt_ptr + offs_d[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0)
    state = tl.zeros((BD, N), dtype=tl.float32)
    tt = tl.arange(0, T)
    last = (tt == T - 1)[:, None, None]
    xb = xz_ptr + pid_b * sxz_b
    db = xd_ptr + pid_b * sxd_b
    yb = y_ptr + pid_b * sy_b
    for l0 in range(0, L, T):
        lt = l0 + tt
        mt = lt < L
        m2 = mt[:, None] & md[None, :]
        xo = offs_d[None, :]
        xc = cb[None, :] + w3[None, :] * tl.load(xb + lt[:, None] * sxz_l + xo, mask=m2, other=0.0).to(tl.float32)
        xc += w2[None, :] * tl.load(xb + (lt - 1)[:, None] * sxz_l + xo, mask=m2 & (lt >= 1)[:, None], other=0.0).to(tl.float32)
        xc += w1[None, :] * tl.load(xb + (lt - 2)[:, None] * sxz_l + xo, mask=m2 & (lt >= 2)[:, None], other=0.0).to(tl.float32)
        xc += w0[None, :] * tl.load(xb + (lt - 3)[:, None] * sxz_l + xo, mask=m2 & (lt >= 3)[:, None], other=0.0).to(tl.float32)
        u = xc / (1.0 + tl.exp(-xc))
        dtr = tl.load(db + lt[:, None] * sxd_l + offs_r[None, :], mask=mt[:, None] & mr[None, :], other=0.0).to(tl.float32)
        dr = tl.sum(Wdt[None, :, :] * dtr[:, None, :], axis=2) + bias[None, :]
        dt = tl.where(dr <= 20.0, tl.log(1.0 + tl.exp(dr)), dr)
        dt = tl.where(m2, dt, 0.0)
        Bt = tl.load(db + lt[:, None] * sxd_l + R + offs_n[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        Ct = tl.load(db + lt[:, None] * sxd_l + R + N + offs_n[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        dA = tl.exp2(dt[:, :, None] * A[None, :, :])
        dBu = (dt * u)[:, :, None] * Bt[:, None, :]
        aa, bb = tl.associative_scan((dA, dBu), 0, _comb)
        xs = aa * state[None, :, :] + bb
        y = tl.sum(xs * Ct[:, None, :], axis=2) + Dv[None, :] * u
        z = tl.load(xb + lt[:, None] * sxz_l + (offs_d + d)[None, :], mask=m2, other=0.0).to(tl.float32)
        y = y * (z / (1.0 + tl.exp(-z)))
        tl.store(yb + lt[:, None] * sy_l + offs_d[None, :], y.to(y_ptr.dtype.element_ty), mask=m2)
        state = tl.sum(tl.where(last, xs, 0.0), axis=0)


SEQ = {"kernel": "seq", "BD": 16, "num_warps": 1}                  # many sequences (the row / column scans)
CHUNKED = {"kernel": "chunked", "BD": 8, "T": 32, "num_warps": 4}  # few sequences (the scans of row / column means)


def _seq_dims(t, axis):
    """(n1, n2, s1, s2, sl): the two sequence dimensions (sizes, strides) and the time stride of t along axis."""
    if t.dim() == 3:
        return t.shape[0], 1, t.stride(0), 0, t.stride(1)
    o = 2 if axis == 1 else 1
    return t.shape[0], t.shape[o], t.stride(0), t.stride(o), t.stride(axis)


def mamba_inner(xz, x_dbl, u, dt, conv_w, conv_b, w_dt, A, D, dt_bias, axis=1, cfg=None):
    """Tensors as in the module docstring ([B, H, W, .] or [B, L, .], unit channel stride); conv_w (d, 4), conv_b (d,),
    w_dt (d, r) (the chunked schedule recomputes u and dt from them), A (d, n) = -exp(A_log), D, dt_bias (d,)
    -> y, d channels, in u's dtype."""
    d = xz.shape[-1] // 2
    n = A.shape[1]
    R = w_dt.shape[1]
    xz, x_dbl, u, dt = [t if t.stride(-1) == 1 else t.contiguous() for t in (xz, x_dbl, u, dt)]
    f = lambda t: t.float().contiguous()                                   # noqa: E731
    conv_w, conv_b, w_dt, A, D, dt_bias = map(f, (conv_w, conv_b, w_dt, A, D, dt_bias))
    y = torch.empty(u.shape, device=u.device, dtype=xz.dtype)
    n1, n2 = _seq_dims(u, axis)[:2]
    L = u.shape[axis]
    cfg = cfg or (SEQ if u.dim() == 4 or n1 * n2 * triton.cdiv(d, SEQ["BD"]) >= 1024 else CHUNKED)
    BD = cfg["BD"]
    if cfg["kernel"] == "seq":
        st = [s for t in (u, dt, xz, x_dbl, y) for s in _seq_dims(t, axis)[2:]]
        _scan_seq[(n1 * n2, triton.cdiv(d, BD))](u, dt, xz, x_dbl, y, A, D, dt_bias, L, d, R, n2, *st,
                                                 N=n, BD=BD, num_warps=cfg["num_warps"])
    else:
        _scan_chunked[(n1, triton.cdiv(d, BD))](xz, x_dbl, y, conv_w, conv_b, w_dt, A, D, dt_bias, L, d, R,
                                                xz.stride(0), xz.stride(1), x_dbl.stride(0), x_dbl.stride(1),
                                                y.stride(0), y.stride(1),
                                                N=n, RP=triton.next_power_of_2(R), BD=BD, T=cfg["T"],
                                                num_warps=cfg["num_warps"])
    return y


@torch.library.custom_op("dbis_xyscannet::mamba_inner", mutates_args=())
def mamba_inner_op(xz: torch.Tensor, x_dbl: torch.Tensor, u: torch.Tensor, dt: torch.Tensor, conv_w: torch.Tensor,
                   conv_b: torch.Tensor, w_dt: torch.Tensor, A: torch.Tensor, D: torch.Tensor,
                   dt_bias: torch.Tensor, axis: int) -> torch.Tensor:
    """The kernel as a torch op, so that torch.compile keeps it as one opaque call (CUDA graphs capture it)."""
    return mamba_inner(xz, x_dbl, u, dt, conv_w, conv_b, w_dt, A, D, dt_bias, axis)


@mamba_inner_op.register_fake
def _(xz, x_dbl, u, dt, conv_w, conv_b, w_dt, A, D, dt_bias, axis):
    return torch.empty(u.shape, device=u.device, dtype=xz.dtype)
