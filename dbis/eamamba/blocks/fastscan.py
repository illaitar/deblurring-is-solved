"""dbisf-EAMamba: the 8-direction selective scan of ExtendedMamba as three Triton kernels on token-major tensors.

The authors run mamba_ssm's selective_scan_fn on the reordered sequences (b, k * d, L): one CUDA thread block per
channel walks the whole sequence (921,600 tokens at 1/1 of a 720p frame), so at batch 1 only 64-128 blocks run.
Here the sequence of every direction is cut into chunks of T tokens that run in parallel (two-level scan):
  pass 1  per chunk, from a zero state: the end state h_c = sum_t exp(A (S_T - S_t)) dt_t u_t B_t (S = cumsum dt) and
          the chunk decay q_c = exp(A S_T)
  pass 2  per channel: the state entering each chunk, H_c = q_{c-1} H_{c-1} + h_{c-1} (an associative scan over chunks)
  pass 3  per chunk: the recurrence x_t = exp(dt_t A) x_{t-1} + dt_t B_t u_t from H_c (an associative scan),
          y_t = <x_t, C_t> + D u_t, written straight to the token's position in the image.
The directions (scan orders, the authors' ScanTransform with the diagonal scan) are a table perm[k, t] -> pixel index,
so no reordered copy of the features is made: the kernels gather the tokens of direction k from the token-major
tensors (B, H, W, C) and scatter y back, which is the authors' restore_scan_transform. Arithmetic in float32.

Inputs (all token-major, contiguous):
  x   (B, H, W, d)                    the scan input u (after the depthwise conv and SiLU), float16 or float32
  pj  (B, H, W, k (d/k + 2 n))        per direction k: dt before bias / softplus (d/k), B (n), C (n)
  A2  (d, n) float32                  -exp(A_log) * log2(e)
  D, dtb (d,) float32
returns y (B, H, W, d) in the dtype of x (float16 under autocast).
"""
import math

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _ld
    _log1p = _ld.log1p
except Exception:                                    # pragma: no cover
    _log1p = None

LOG2E = 1.4426950408889634


@triton.jit
def _comb(a1, b1, a2, b2):
    return a1 * a2, b1 * a2 + b2


@triton.jit
def _softplus(x):
    # torch.nn.functional.softplus (beta 1, threshold 20)
    return tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))


@triton.jit
def _load(X, PJ, PERM, A2, DTB, b, g, cb, c, L, DI, WPJ,
          HD: tl.constexpr, CB: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    t = c * T + tl.arange(0, T)
    mt = t < L
    p = tl.load(PERM + g * L + t, mask=mt, other=0).to(tl.int64)
    j = cb * CB + tl.arange(0, CB)
    ch = g * HD + j
    s = tl.arange(0, N)
    rx = X + b.to(tl.int64) * L * DI + p * DI
    u = tl.load(rx[:, None] + ch[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
    rp = PJ + b.to(tl.int64) * L * WPJ + p * WPJ + g * (HD + 2 * N)
    dtr = tl.load(rp[:, None] + j[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
    Bm = tl.load(rp[:, None] + HD + s[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
    Cm = tl.load(rp[:, None] + HD + N + s[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
    dt = _softplus(dtr + tl.load(DTB + ch)[None, :])
    dt = tl.where(mt[:, None], dt, 0.0)
    A = tl.load(A2 + ch[:, None] * N + s[None, :])
    return p, mt, ch, s, u, dt, Bm, Cm, A


@triton.jit
def _pass1(X, PJ, PERM, A2, DTB, SO, QO, L, NC, DI, WPJ, NCB, NGCB, KG,
           HD: tl.constexpr, CB: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    cb = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.program_id(2) % KG
    b = tl.program_id(2) // KG
    gcb = g * NCB + cb
    p, mt, ch, s, u, dt, Bm, Cm, A = _load(X, PJ, PERM, A2, DTB, b, g, cb, c, L, DI, WPJ, HD, CB, N, T)
    S = tl.cumsum(dt, axis=0)                                    # [T, CB]
    St = tl.sum(dt, axis=0)                                      # [CB]
    w = tl.exp2((St[None, :] - S)[:, :, None] * A[None, :, :])   # [T, CB, N]
    bb = (dt * u)[:, :, None] * Bm[:, None, :]
    h = tl.sum(w * bb, axis=0)                                   # [CB, N]
    q = tl.exp2(St[:, None] * A)
    off = ((b * NGCB + gcb) * NC + c).to(tl.int64) * (CB * N) + tl.arange(0, CB)[:, None] * N + s[None, :]
    tl.store(SO + off, h)
    tl.store(QO + off, q)


@triton.jit
def _pass2(SO, QO, HI, NC, NGCB, M: tl.constexpr, MB: tl.constexpr, NB: tl.constexpr):
    r = tl.program_id(1) + tl.program_id(2) * NGCB
    base = r.to(tl.int64) * NC * M
    m = tl.program_id(0) * MB + tl.arange(0, MB)
    carry = tl.zeros([MB], dtype=tl.float32)
    tl.store(HI + base + m, carry)
    rows = tl.arange(0, NB)
    for i in range(0, NC, NB):
        jj = i + rows
        mj = jj < NC
        off = base + jj.to(tl.int64)[:, None] * M + m[None, :]
        q = tl.load(QO + off, mask=mj[:, None], other=1.0)
        h = tl.load(SO + off, mask=mj[:, None], other=0.0)
        aq, hs = tl.associative_scan((q, h), 0, _comb)
        hinc = aq * carry[None, :] + hs
        tl.store(HI + off + M, hinc, mask=(jj + 1 < NC)[:, None])
        carry = tl.sum(tl.where((rows == NB - 1)[:, None], hinc, 0.0), axis=0)


@triton.jit
def _pass3(X, PJ, PERM, A2, DTB, DV, HI, Y, L, NC, DI, WPJ, NCB, NGCB, KG,
           HD: tl.constexpr, CB: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    cb = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.program_id(2) % KG
    b = tl.program_id(2) // KG
    gcb = g * NCB + cb
    p, mt, ch, s, u, dt, Bm, Cm, A = _load(X, PJ, PERM, A2, DTB, b, g, cb, c, L, DI, WPJ, HD, CB, N, T)
    a = tl.exp2(dt[:, :, None] * A[None, :, :])                  # [T, CB, N]
    bb = (dt * u)[:, :, None] * Bm[:, None, :]
    off = ((b * NGCB + gcb) * NC + c).to(tl.int64) * (CB * N) + tl.arange(0, CB)[:, None] * N + s[None, :]
    hin = tl.load(HI + off)                                      # [CB, N]
    first = tl.arange(0, T) == 0
    bb = bb + tl.where(first[:, None, None], a * hin[None, :, :], 0.0)
    _, h = tl.associative_scan((a, bb), 0, _comb)
    y = tl.sum(h * Cm[:, None, :], axis=2) + u * tl.load(DV + ch)[None, :]
    ry = Y + b.to(tl.int64) * L * DI + p * DI
    tl.store(ry[:, None] + ch[None, :], y, mask=mt[:, None])


@triton.jit
def _tok(bx, bp, PERM, g, L, t, DI, WPJ, ch, j, s, HD: tl.constexpr, N: tl.constexpr):
    ok = t < L
    p = tl.load(PERM + g * L + t, mask=ok, other=0).to(tl.int64)
    u = tl.load(bx + p * DI + ch).to(tl.float32)
    rp = bp + p * WPJ
    dtr = tl.load(rp + j).to(tl.float32)
    Bv = tl.load(rp + HD + s).to(tl.float32)
    Cv = tl.load(rp + HD + N + s).to(tl.float32)
    return ok, p, u, dtr, Bv, Cv


@triton.jit
def _seq(X, PJ, PERM, A2, DTB, DV, HI, Y, SO, QO, L, NC, DI, WPJ, NCB, NGCB, KG,
         HD: tl.constexpr, CB: tl.constexpr, N: tl.constexpr, T: tl.constexpr, FINAL: tl.constexpr):
    """Token by token over one chunk, the state [CB, N] in registers (next token's loads issued before the update).
    FINAL = False: pass 1 (from a zero state; end state and decay of the chunk). FINAL = True: pass 3 (from the state
    entering the chunk; y written to the tokens' pixels)."""
    cb = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.program_id(2) % KG
    b = tl.program_id(2) // KG
    gcb = g * NCB + cb
    j = cb * CB + tl.arange(0, CB)
    ch = g * HD + j
    s = tl.arange(0, N)
    A = tl.load(A2 + ch[:, None] * N + s[None, :])
    dtb = tl.load(DTB + ch)
    off = ((b * NGCB + gcb) * NC + c).to(tl.int64) * (CB * N) + tl.arange(0, CB)[:, None] * N + s[None, :]
    if FINAL:
        h = tl.load(HI + off)
        dv = tl.load(DV + ch)
    else:
        h = tl.zeros([CB, N], dtype=tl.float32)
        st = tl.zeros([CB], dtype=tl.float32)
    bx = X + b.to(tl.int64) * L * DI
    bp = PJ + b.to(tl.int64) * L * WPJ + g * (HD + 2 * N)
    by = Y + b.to(tl.int64) * L * DI
    t0 = c * T
    ok, p, u, dtr, Bv, Cv = _tok(bx, bp, PERM, g, L, t0, DI, WPJ, ch, j, s, HD, N)
    for i in range(T):
        ok1, p1, u1, dtr1, Bv1, Cv1 = _tok(bx, bp, PERM, g, L, t0 + i + 1, DI, WPJ, ch, j, s, HD, N)
        dt = _softplus(dtr + dtb)
        dt = tl.where(ok, dt, 0.0)
        h = tl.exp2(dt[:, None] * A) * h + (dt * u)[:, None] * Bv[None, :]
        if FINAL:
            y = tl.sum(h * Cv[None, :], axis=1) + u * dv
            tl.store(by + p * DI + ch, y, mask=(ch >= 0) & ok)
        else:
            st += dt
        ok, p, u, dtr, Bv, Cv = ok1, p1, u1, dtr1, Bv1, Cv1
    if not FINAL:
        tl.store(SO + off, h)
        tl.store(QO + off, tl.exp2(st[:, None] * A))


@triton.jit
def _seqT(X, PJ, PERM, A2, DTB, DV, HI, Y, SO, QO, L, NC, DI, WPJ, NCB, NGCB, KG,
         HD: tl.constexpr, CB: tl.constexpr, N: tl.constexpr, T: tl.constexpr, FINAL: tl.constexpr):
    """_seq with the state as [N, CB] (the sum over N inside each thread). Token by token over one chunk, the state [CB, N] in registers (next token's loads issued before the update).
    FINAL = False: pass 1 (from a zero state; end state and decay of the chunk). FINAL = True: pass 3 (from the state
    entering the chunk; y written to the tokens' pixels)."""
    cb = tl.program_id(0)
    c = tl.program_id(1)
    g = tl.program_id(2) % KG
    b = tl.program_id(2) // KG
    gcb = g * NCB + cb
    j = cb * CB + tl.arange(0, CB)
    ch = g * HD + j
    s = tl.arange(0, N)
    A = tl.load(A2 + ch[None, :] * N + s[:, None])
    dtb = tl.load(DTB + ch)
    off = ((b * NGCB + gcb) * NC + c).to(tl.int64) * (CB * N) + tl.arange(0, CB)[None, :] * N + s[:, None]
    if FINAL:
        h = tl.load(HI + off)
        dv = tl.load(DV + ch)
    else:
        h = tl.zeros([N, CB], dtype=tl.float32)
        st = tl.zeros([CB], dtype=tl.float32)
    bx = X + b.to(tl.int64) * L * DI
    bp = PJ + b.to(tl.int64) * L * WPJ + g * (HD + 2 * N)
    by = Y + b.to(tl.int64) * L * DI
    t0 = c * T
    ok, p, u, dtr, Bv, Cv = _tok(bx, bp, PERM, g, L, t0, DI, WPJ, ch, j, s, HD, N)
    for i in range(T):
        ok1, p1, u1, dtr1, Bv1, Cv1 = _tok(bx, bp, PERM, g, L, t0 + i + 1, DI, WPJ, ch, j, s, HD, N)
        dt = _softplus(dtr + dtb)
        dt = tl.where(ok, dt, 0.0)
        h = tl.exp2(dt[None, :] * A) * h + (dt * u)[None, :] * Bv[:, None]
        if FINAL:
            y = tl.sum(h * Cv[:, None], axis=0) + u * dv
            tl.store(by + p * DI + ch, y, mask=(ch >= 0) & ok)
        else:
            st += dt
        ok, p, u, dtr, Bv, Cv = ok1, p1, u1, dtr1, Bv1, Cv1
    if not FINAL:
        tl.store(SO + off, h)
        tl.store(QO + off, tl.exp2(st[None, :] * A))


# ------------------------------------------------------------------------------------------------ scan orders
def perm_table(h, w, device, scan_transform):
    """perm[k, t] = pixel index (row-major) of token t of direction k: the authors' ScanTransform applied to the pixel
    indices themselves (one channel per direction). Not cached here: the network keeps the tables of its last sizes."""
    k = scan_transform.scan_count
    L = h * w
    pos = torch.arange(L, dtype=torch.float64, device=device).view(1, 1, L).expand(1, k, L).contiguous()
    out = scan_transform.apply_scan_transform(pos, (h, w))               # (1, k, 1, L)
    return out.view(k, L).round().to(torch.int32).contiguous()


CFG = {"T": 64, "CBMAX": 8, "NB": 128, "MB": 16, "w1": 4, "w3": 4, "w2": 4}
# per channel count d (= the U-Net level), tuned at 1280x720 on an A100 (scanbench*.py; logs/scanbench4.log):
#   seq1: pass 1 token by token (else the closed form), seq: pass 3 token by token (else an associative scan),
#   tr: pass 3 with the state as [N, CB]; T tokens per chunk, CB channels per program, w* warps
BEST = {64: dict(CFG, T=64, CBMAX=8, w1=2, w3=1, seq=1, tr=1),
        128: dict(CFG, T=32, CBMAX=16, w1=2, w3=1, seq=1, tr=1),
        256: dict(CFG, T=32, CBMAX=32, w1=1, w3=1, seq=1, seq1=1),
        512: dict(CFG, T=32, CBMAX=64, w1=2, w3=1, seq=1, seq1=1)}


def scan(x, pj, A2, D, dtb, perm, n, cfg=None):
    """y (B, H, W, d) (dtype of x; float32 arithmetic) from x (B, H, W, d), pj (B, H, W, k (d/k + 2n)) and perm (k, L): see the module doc."""
    B, H, W, d = x.shape
    k, L = perm.shape
    hd = d // k
    assert x.is_contiguous() and pj.is_contiguous() and pj.shape[-1] == k * (hd + 2 * n) and L == H * W
    cfg = cfg or BEST.get(d, CFG)
    T = cfg["T"]
    CB = min(hd, cfg["CBMAX"])
    ncb = hd // CB
    ngcb = k * ncb
    nc = -(-L // T)
    so = torch.empty(B * ngcb * nc * CB * n, device=x.device, dtype=torch.float32)
    qo = torch.empty_like(so)
    hi = torch.empty_like(so)
    y = torch.empty(B, H, W, d, device=x.device, dtype=x.dtype)          # float16 under autocast
    grid = (ncb, nc, k * B)
    M = CB * n
    MB = min(M, cfg["MB"])
    a1 = (x, pj, perm, A2, dtb)
    a2 = (L, nc, d, pj.shape[-1], ncb, ngcb, k)
    if cfg.get("seq1"):
        _seq[grid](*a1, D, hi, y, so, qo, *a2, HD=hd, CB=CB, N=n, T=T, FINAL=False, num_warps=cfg["w1"])
    else:
        _pass1[grid](*a1, so, qo, *a2, HD=hd, CB=CB, N=n, T=T, num_warps=cfg["w1"])
    _pass2[(M // MB, ngcb, B)](so, qo, hi, nc, ngcb, M=M, MB=MB, NB=cfg["NB"], num_warps=cfg["w2"])
    if cfg.get("seq"):
        (_seqT if cfg.get("tr") else _seq)[grid](*a1, D, hi, y, so, qo, *a2, HD=hd, CB=CB, N=n, T=T, FINAL=True, num_warps=cfg["w3"])
    else:
        _pass3[grid](*a1, D, hi, y, *a2, HD=hd, CB=CB, N=n, T=T, num_warps=cfg["w3"])
    return y


# ------------------------------------------------------------------------------------------------ torch op
@torch.library.custom_op("dbis_eamamba::scan", mutates_args=())
def scan_op(x: torch.Tensor, pj: torch.Tensor, A2: torch.Tensor, D: torch.Tensor, dtb: torch.Tensor,
            perm: torch.Tensor, n: int) -> torch.Tensor:
    return scan(x.contiguous(), pj.contiguous(), A2, D, dtb, perm, n)


@scan_op.register_fake
def _(x, pj, A2, D, dtb, perm, n):
    return x.new_empty(x.shape)
