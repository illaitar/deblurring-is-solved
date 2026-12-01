"""Tile-parallel variant of the NSS scan kernel (trial): tiles of BT tokens, pass 0 via cumulative dt (end state as a
weighted sum), pass 1 via tl.associative_scan along the tile."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _softplus(x):
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


@triton.jit
def _comb(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.jit
def _nss_tile(xc, xdbl, ids, wdt, dtb, A, Dp, hbuf, sbuf, y, ysum, L, T, NC,
              Di: tl.constexpr, K: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, N: tl.constexpr,
              BD: tl.constexpr, BT: tl.constexpr, PASS: tl.constexpr):
    c = tl.program_id(0)
    dblk = tl.program_id(1)
    bk = tl.program_id(2)
    b = bk // K
    k = bk % K
    d = dblk * BD + tl.arange(0, BD)
    n = tl.arange(0, N)
    r = tl.arange(0, RP)
    t = tl.arange(0, BT)
    rm = r < R
    E: tl.constexpr = K * (R + 2 * N)
    kd = k * Di + d
    WdT = tl.load(wdt + kd[None, :] * R + r[:, None], mask=rm[:, None], other=0.0)      # [RP, BD]
    bias = tl.load(dtb + kd)
    Aa = tl.load(A + kd[:, None] * N + n[None, :])                                       # [BD, N]
    Dd = tl.load(Dp + kd)
    soff = (bk * NC + c).to(tl.int64)
    hoff = (soff * Di + d[:, None]) * N + n[None, :]
    last = (t == BT - 1)[:, None, None]
    if PASS == 0:
        h = tl.zeros((BD, N), dtype=tl.float32)
        sdt = tl.zeros((BD,), dtype=tl.float32)
    else:
        h = tl.load(hbuf + hoff)
        acc = tl.zeros((BD,), dtype=tl.float32)
    l0 = c * T
    ibase = ids + k * L
    for t0 in range(0, T, BT):
        l = l0 + t0 + t
        valid = l < L
        p = tl.load(ibase + tl.minimum(l, L - 1))
        row = b.to(tl.int64) * L + p
        u = tl.load(xc + row[:, None] * Di + d[None, :]).to(tl.float32)                  # [BT, BD]
        base = xdbl + row * E + k * (R + 2 * N)
        dtr = tl.load(base[:, None] + r[None, :], mask=rm[None, :], other=0.0).to(tl.float32)   # [BT, RP]
        Bv = tl.load(base[:, None] + R + n[None, :]).to(tl.float32)                      # [BT, N]
        dt = tl.dot(dtr, WdT, input_precision="ieee") + bias[None, :]                    # [BT, BD]
        dt = _softplus(dt)
        dt = tl.where(valid[:, None], dt, 0.0)
        bx = (dt * u)[:, :, None] * Bv[:, None, :]                                       # [BT, BD, N]
        if PASS == 0:
            cs = tl.cumsum(dt, axis=0)
            tot = tl.sum(dt, axis=0)                                                     # [BD]
            wgt = tl.exp((tot[None, :] - cs)[:, :, None] * Aa[None, :, :])
            h = tl.exp(tot[:, None] * Aa) * h + tl.sum(wgt * bx, axis=0)
            sdt += tot
        else:
            dA = tl.exp(dt[:, :, None] * Aa[None, :, :])
            a_s, b_s = tl.associative_scan((dA, bx), 0, _comb)
            hs = a_s * h[None, :, :] + b_s
            Cv = tl.load(base[:, None] + R + N + n[None, :]).to(tl.float32)              # [BT, N]
            yv = tl.sum(hs * Cv[:, None, :], axis=2) + Dd[None, :] * u                   # [BT, BD]
            tl.store(y + row[:, None] * (K * Di) + kd[None, :], yv.to(y.dtype.element_ty), mask=valid[:, None])
            acc += tl.sum(tl.where(valid[:, None], yv, 0.0), axis=0)
            h = tl.sum(tl.where(last, hs, 0.0), axis=0)
    if PASS == 0:
        tl.store(hbuf + hoff, h)
        tl.store(sbuf + soff * Di + d, sdt)
    else:
        tl.atomic_add(ysum + bk * Di + d, acc)


@triton.jit
def _nss_carry(hbuf, sbuf, A, NC, Di: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BD: tl.constexpr):
    dblk = tl.program_id(0)
    bk = tl.program_id(1)
    k = bk % K
    d = dblk * BD + tl.arange(0, BD)
    n = tl.arange(0, N)
    Aa = tl.load(A + (k * Di + d[:, None]) * N + n[None, :])
    H = tl.zeros((BD, N), dtype=tl.float32)
    for c in range(0, NC):
        soff = (bk * NC + c).to(tl.int64)
        off = (soff * Di + d[:, None]) * N + n[None, :]
        he = tl.load(hbuf + off)
        s = tl.load(sbuf + soff * Di + d)
        tl.store(hbuf + off, H)
        H = tl.exp(s[:, None] * Aa) * H + he


OVERRIDE = None                                     # (T, BD, num_warps, BT)


def _plan(L, Di, N):
    T = max(64, min(2048, 1 << max(0, round(math.log2(math.sqrt(L) * 1.5)))))
    BD = 16
    return T, BD, 4, 16


def nss_scan_impl(xc, xdbl, ids, wdt, dtb, A, D, out_dtype=torch.float16):
    B, L, Di = xc.shape
    K, _, R = wdt.shape
    N = A.shape[-1]
    T, BD, nw, BT = OVERRIDE or _plan(L, Di, N)
    BT = min(BT, T)
    NC = -(-L // T)
    dev = xc.device
    hbuf = torch.empty(B * K * NC * Di * N, device=dev, dtype=torch.float32)
    sbuf = torch.empty(B * K * NC * Di, device=dev, dtype=torch.float32)
    y = torch.empty(B, L, K, Di, device=dev, dtype=out_dtype)
    ysum = torch.zeros(B, K, Di, device=dev, dtype=torch.float32)
    RP = max(16, triton.next_power_of_2(R))
    args = (xc.contiguous(), xdbl.contiguous(), ids, wdt, dtb, A, D, hbuf, sbuf, y, ysum, L, T, NC)
    grid = (NC, Di // BD, B * K)
    _nss_tile[grid](*args, Di=Di, K=K, R=R, RP=RP, N=N, BD=BD, BT=BT, PASS=0, num_warps=nw)
    bdc = 8 if N <= 16 else 4
    _nss_carry[(Di // bdc, B * K)](hbuf, sbuf, A, NC, Di=Di, K=K, N=N, BD=bdc, num_warps=1)
    _nss_tile[grid](*args, Di=Di, K=K, R=R, RP=RP, N=N, BD=BD, BT=BT, PASS=1, num_warps=nw)
    return y, ysum
