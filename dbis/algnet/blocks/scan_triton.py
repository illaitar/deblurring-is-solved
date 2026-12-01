"""dbisf: the selective scan of the Mamba block (blocks/mamba.py selective_scan) as a Triton kernel, float32 inside.

scan(u, delta, A, B, C, D, z, dt_bias) -> y (b, d, L) float32, with
    dt = softplus(delta + dt_bias), x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l, y_l = <x_l, C_l> + D u_l, y *= silu(z).
u, delta, z: (b, d, L); B, C: (b, n, L) (strided views of one tensor are fine, the last stride must be 1); A: (d, n)
float32 (negative); D, dt_bias: (d,) float32. The sequence is cut into chunks of CH tokens: pass 1 gives every chunk's
end state from a zero start and its decay exp(A sum dt) (a weighted sum, no scan), pass 2 carries the states from chunk to chunk, pass 3 runs every
chunk again from its true start state and writes y. Inside a chunk, blocks of BL tokens are scanned in parallel
(tl.associative_scan) and the state is carried from block to block. Registered as the custom op dbis_algnet::scan so
that torch.compile treats it as one opaque call (CUDA graphs work: no host sync)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _comb(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _scan_kernel(u_ptr, dl_ptr, z_ptr, B_ptr, C_ptr, A_ptr, D_ptr, bias_ptr, y_ptr, h_ptr, p_ptr,
                 d, L, CH, nchunk,
                 s_ub, s_ud, s_lb, s_ld, s_zb, s_zd, s_bb, s_bn, s_cb, s_cn, s_yb, s_yd,
                 N: tl.constexpr, DB: tl.constexpr, BL: tl.constexpr, MODE: tl.constexpr):
    # MODE 0: one chunk, zero start, write y. 1: chunk end states (h_ptr) and decays (p_ptr). 2: start states from
    # h_ptr, write y.
    pid_d = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    dd = pid_d * DB + tl.arange(0, DB)
    nn = tl.arange(0, N)
    dmask = dd < d
    A = tl.load(A_ptr + dd[:, None] * N + nn[None, :], mask=dmask[:, None], other=0.0)          # [DB, N]
    bias = tl.load(bias_ptr + dd, mask=dmask, other=0.0)
    Dv = tl.load(D_ptr + dd, mask=dmask, other=0.0)
    hidx = ((pid_b * d + dd)[:, None] * nchunk + pid_c) * N + nn[None, :]                       # (b, d, chunk, n)
    if MODE == 2:
        h = tl.load(h_ptr + hidx, mask=dmask[:, None], other=0.0)
    else:
        h = tl.zeros([DB, N], dtype=tl.float32)
    dtsum = tl.zeros([DB], dtype=tl.float32)
    start = pid_c * CH
    end = tl.minimum(start + CH, L)
    lr = tl.arange(0, BL)
    last = (lr == BL - 1)[None, :, None]
    for s in range(start, end, BL):
        ll = s + lr
        lmask = ll < end
        m2 = dmask[:, None] & lmask[None, :]
        dl = tl.load(dl_ptr + pid_b * s_lb + dd[:, None] * s_ld + ll[None, :], mask=m2, other=0.0).to(tl.float32)
        dl = dl + bias[:, None]
        dt = tl.where(dl <= 20.0, tl.log(1.0 + tl.exp(dl)), dl)
        dt = tl.where(m2, dt, 0.0)
        u = tl.load(u_ptr + pid_b * s_ub + dd[:, None] * s_ud + ll[None, :], mask=m2, other=0.0).to(tl.float32)
        Bv = tl.load(B_ptr + pid_b * s_bb + nn[None, :] * s_bn + ll[:, None], mask=lmask[:, None],
                     other=0.0).to(tl.float32)                                                    # [BL, N]
        dA = tl.exp(dt[:, :, None] * A[:, None, :])                                                 # [DB, BL, N]
        dBu = (dt * u)[:, :, None] * Bv[None, :, :]
        ac, bc = tl.associative_scan((dA, dBu), axis=1, combine_fn=_comb)
        hs = ac * h[:, None, :] + bc
        if MODE != 1:
            Cv = tl.load(C_ptr + pid_b * s_cb + nn[None, :] * s_cn + ll[:, None], mask=lmask[:, None],
                         other=0.0).to(tl.float32)
            y = tl.sum(hs * Cv[None, :, :], axis=2) + Dv[:, None] * u                               # [DB, BL]
            z = tl.load(z_ptr + pid_b * s_zb + dd[:, None] * s_zd + ll[None, :], mask=m2, other=0.0).to(tl.float32)
            y = y * (z / (1.0 + tl.exp(-z)))
            tl.store(y_ptr + pid_b * s_yb + dd[:, None] * s_yd + ll[None, :], y, mask=m2)
        else:
            dtsum += tl.sum(dt, axis=1)
        h = tl.sum(tl.where(last, hs, 0.0), axis=1)                                                 # masked tail: dA 1, dBu 0
    if MODE == 1:
        tl.store(h_ptr + hidx, h, mask=dmask[:, None])
        tl.store(p_ptr + hidx, tl.exp(A * dtsum[:, None]), mask=dmask[:, None])


@triton.jit
def _chunk_end_kernel(u_ptr, dl_ptr, B_ptr, A_ptr, bias_ptr, h_ptr, p_ptr, d, L, CH, nchunk,
                      s_ub, s_ud, s_lb, s_ld, s_bb, s_bn, s_bl,
                      N: tl.constexpr, DB: tl.constexpr, BL: tl.constexpr):
    # pass 1 without a scan: the end state of a chunk from a zero start is a weighted sum,
    # x_end = sum_l exp(A (S_end - S_l)) dt_l u_l B_l (S: running sum of dt, all exponents <= 0), block by block.
    pid_d = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    dd = pid_d * DB + tl.arange(0, DB)
    nn = tl.arange(0, N)
    dmask = dd < d
    A = tl.load(A_ptr + dd[:, None] * N + nn[None, :], mask=dmask[:, None], other=0.0)
    bias = tl.load(bias_ptr + dd, mask=dmask, other=0.0)
    h = tl.zeros([DB, N], dtype=tl.float32)
    tot = tl.zeros([DB], dtype=tl.float32)
    start = pid_c * CH
    end = tl.minimum(start + CH, L)
    lr = tl.arange(0, BL)
    for s in range(start, end, BL):
        ll = s + lr
        lmask = ll < end
        m2 = dmask[:, None] & lmask[None, :]
        dl = tl.load(dl_ptr + pid_b * s_lb + dd[:, None] * s_ld + ll[None, :], mask=m2, other=0.0).to(tl.float32)
        dl = dl + bias[:, None]
        dt = tl.where(dl <= 20.0, tl.log(1.0 + tl.exp(dl)), dl)
        dt = tl.where(m2, dt, 0.0)
        u = tl.load(u_ptr + pid_b * s_ub + dd[:, None] * s_ud + ll[None, :], mask=m2, other=0.0).to(tl.float32)
        Bv = tl.load(B_ptr + pid_b * s_bb + nn[None, :] * s_bn + ll[:, None] * s_bl, mask=lmask[:, None],
                     other=0.0).to(tl.float32)
        bsum = tl.sum(dt, axis=1)
        suf = tl.maximum(bsum[:, None] - tl.cumsum(dt, axis=1), 0.0)
        e = tl.exp(suf[:, :, None] * A[:, None, :])
        h = tl.exp(bsum[:, None] * A) * h + tl.sum(e * ((dt * u)[:, :, None] * Bv[None, :, :]), axis=1)
        tot += bsum
    hidx = ((pid_b * d + dd)[:, None] * nchunk + pid_c) * N + nn[None, :]
    tl.store(h_ptr + hidx, h, mask=dmask[:, None])
    tl.store(p_ptr + hidx, tl.exp(A * tot[:, None]), mask=dmask[:, None])

@triton.jit
def _carry_kernel(h_ptr, p_ptr, nchunk, N: tl.constexpr):
    # one (b, d): states at the chunk ends (from zero) -> states at the chunk starts, in place.
    row = tl.program_id(0)
    nn = tl.arange(0, N)
    base = row * nchunk * N
    h = tl.zeros([N], dtype=tl.float32)
    for c in range(nchunk):
        x = tl.load(h_ptr + base + c * N + nn)
        p = tl.load(p_ptr + base + c * N + nn)
        tl.store(h_ptr + base + c * N + nn, h)
        h = p * h + x


CFG = {"DB": 4, "BL": 32, "CH": 4096, "warps": 4, "EDB": 4, "EBL": 32, "ewarps": 4}


def scan_ref_shapes(u, B):
    return u.shape[0], u.shape[1], u.shape[2], B.shape[1]


def _scan(u, delta, A, B, C, D, z, dt_bias):
    b, d, L = u.shape
    n = A.shape[1]
    assert u.stride(2) == 1 and delta.stride(2) == 1 and z.stride(2) == 1 and B.stride(2) == 1 and C.stride(2) == 1
    y = torch.empty(b, d, L, device=u.device, dtype=torch.float32)
    DB, BL, CH, nw = CFG["DB"], CFG["BL"], CFG["CH"], CFG["warps"]
    nchunk = triton.cdiv(L, CH)
    gd = triton.cdiv(d, DB)
    args = (u.stride(0), u.stride(1), delta.stride(0), delta.stride(1), z.stride(0), z.stride(1),
            B.stride(0), B.stride(1), C.stride(0), C.stride(1), y.stride(0), y.stride(1))
    if nchunk == 1:
        _scan_kernel[(gd, 1, b)](u, delta, z, B, C, A, D, dt_bias, y, y, y, d, L, CH, 1, *args,
                                 N=n, DB=DB, BL=BL, MODE=0, num_warps=nw)
        return y
    h = torch.empty(b, d, nchunk, n, device=u.device, dtype=torch.float32)
    p = torch.empty_like(h)
    EDB = CFG["EDB"]
    _chunk_end_kernel[(triton.cdiv(d, EDB), nchunk, b)](
        u, delta, B, A, dt_bias, h, p, d, L, CH, nchunk, u.stride(0), u.stride(1), delta.stride(0), delta.stride(1),
        B.stride(0), B.stride(1), B.stride(2), N=n, DB=EDB, BL=CFG["EBL"], num_warps=CFG["ewarps"])
    _carry_kernel[(b * d,)](h, p, nchunk, N=n, num_warps=1)
    _scan_kernel[(gd, nchunk, b)](u, delta, z, B, C, A, D, dt_bias, y, h, p, d, L, CH, nchunk, *args,
                                  N=n, DB=DB, BL=BL, MODE=2, num_warps=nw)
    return y


@torch.library.custom_op("dbis_algnet::scan", mutates_args=())
def scan(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, D: torch.Tensor,
         z: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    return _scan(u, delta, A, B, C, D, z, dt_bias)


@scan.register_fake
def _(u, delta, A, B, C, D, z, dt_bias):
    return u.new_empty(u.shape, dtype=torch.float32)


# ------------------------------------------------------------------------------------------------ token-major, sequential
@triton.jit
def _seq_kernel(u_ptr, dl_ptr, z_ptr, B_ptr, C_ptr, A_ptr, D_ptr, bias_ptr, y_ptr, h_ptr, p_ptr,
                d, L, CH, nchunk, s_u, s_dl, s_z, s_b, s_c, s_y, sb_u, sb_dl, sb_z, sb_b, sb_c, sb_y,
                N: tl.constexpr, DB: tl.constexpr, MODE: tl.constexpr):
    # token-major tensors (b, L, d) and (b, L, n), the last stride 1, s_* = stride of one token, sb_* = of one batch.
    # One program: DB channels x all N states, the tokens of one chunk one after another (no scan); the state of every
    # (channel, n) lives in one register. MODE as in _scan_kernel.
    pid_d = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)
    dd = pid_d * DB + tl.arange(0, DB)
    nn = tl.arange(0, N)
    dmask = dd < d
    A = tl.load(A_ptr + dd[:, None] * N + nn[None, :], mask=dmask[:, None], other=0.0)
    bias = tl.load(bias_ptr + dd, mask=dmask, other=0.0)
    Dv = tl.load(D_ptr + dd, mask=dmask, other=0.0)
    hidx = ((pid_b * d + dd)[:, None] * nchunk + pid_c) * N + nn[None, :]
    if MODE == 2:
        h = tl.load(h_ptr + hidx, mask=dmask[:, None], other=0.0)
    else:
        h = tl.zeros([DB, N], dtype=tl.float32)
    tot = tl.zeros([DB], dtype=tl.float32)
    start = pid_c * CH
    end = tl.minimum(start + CH, L)
    u_p = u_ptr + pid_b * sb_u + dd
    dl_p = dl_ptr + pid_b * sb_dl + dd
    z_p = z_ptr + pid_b * sb_z + dd
    y_p = y_ptr + pid_b * sb_y + dd
    b_p = B_ptr + pid_b * sb_b + nn
    c_p = C_ptr + pid_b * sb_c + nn
    for l in range(start, end):
        dl = tl.load(dl_p + l * s_dl, mask=dmask, other=0.0).to(tl.float32) + bias
        dt = tl.where(dl <= 20.0, tl.log(1.0 + tl.exp(dl)), dl)
        u = tl.load(u_p + l * s_u, mask=dmask, other=0.0).to(tl.float32)
        Bv = tl.load(b_p + l * s_b).to(tl.float32)
        h = tl.exp(dt[:, None] * A) * h + (dt * u)[:, None] * Bv[None, :]
        if MODE == 1:
            tot += dt
        else:
            Cv = tl.load(c_p + l * s_c).to(tl.float32)
            y = tl.sum(h * Cv[None, :], axis=1) + Dv * u
            z = tl.load(z_p + l * s_z, mask=dmask, other=0.0).to(tl.float32)
            tl.store(y_p + l * s_y, y * (z / (1.0 + tl.exp(-z))), mask=dmask)
    if MODE == 1:
        tl.store(h_ptr + hidx, h, mask=dmask[:, None])
        tl.store(p_ptr + hidx, tl.exp(A * tot[:, None]), mask=dmask[:, None])


CFG_TM = {"DB": 64, "CH": None, "warps": 2}     # CH None: 64 tokens up to L = 16384, else 256 (A100 sweep)


def _scan_tm(u, delta, A, B, C, D, z, dt_bias):
    b, L, d = u.shape
    n = A.shape[1]
    for t in (u, delta, z, B, C):
        assert t.stride(2) == 1
    y = torch.empty(b, L, d, device=u.device, dtype=torch.float32)
    DB, CH, nw = CFG_TM["DB"], CFG_TM["CH"], CFG_TM["warps"]
    CH = CH or (64 if L <= 16384 else 256)
    nchunk = triton.cdiv(L, CH)
    gd = triton.cdiv(d, DB)
    args = (u.stride(1), delta.stride(1), z.stride(1), B.stride(1), C.stride(1), y.stride(1),
            u.stride(0), delta.stride(0), z.stride(0), B.stride(0), C.stride(0), y.stride(0))
    if nchunk == 1:
        _seq_kernel[(gd, 1, b)](u, delta, z, B, C, A, D, dt_bias, y, y, y, d, L, CH, 1, *args,
                                N=n, DB=DB, MODE=0, num_warps=nw)
        return y
    h = torch.empty(b, d, nchunk, n, device=u.device, dtype=torch.float32)
    p = torch.empty_like(h)
    _seq_kernel[(gd, nchunk, b)](u, delta, z, B, C, A, D, dt_bias, y, h, p, d, L, CH, nchunk, *args,
                                 N=n, DB=DB, MODE=1, num_warps=nw)
    _carry_kernel[(b * d,)](h, p, nchunk, N=n, num_warps=1)
    _seq_kernel[(gd, nchunk, b)](u, delta, z, B, C, A, D, dt_bias, y, h, p, d, L, CH, nchunk, *args,
                                 N=n, DB=DB, MODE=2, num_warps=nw)
    return y


@torch.library.custom_op("dbis_algnet::scan_tm", mutates_args=())
def scan_tm(u: torch.Tensor, delta: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
            D: torch.Tensor, z: torch.Tensor, dt_bias: torch.Tensor) -> torch.Tensor:
    """Token-major selective scan: u, delta, z (b, L, d); B, C (b, L, n) -> y (b, L, d) float32."""
    return _scan_tm(u, delta, A, B, C, D, z, dt_bias)


@scan_tm.register_fake
def _(u, delta, A, B, C, D, z, dt_bias):
    return u.new_empty(u.shape, dtype=torch.float32)
