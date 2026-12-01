"""dbisf-MaIR: the four-way NSS selective scan of LoSh2D as one Triton kernel (in place of mamba_ssm's CUDA
selective_scan_fn and the gather / scatter along the scan orders), registered as the custom op dbis_mair::nss_scan so
that torch.compile takes the rest of the block around it.

What the op computes, for every scan order k of the K = 4 NSS orders and every inner channel d (the authors' LoSh2D
forward_core with the gather mair_ids_scan, the scan, and the inverse mair_ids_inverse):
    u_l = xc[ids_k[l], d],  dt_l = softplus(<Wdt[k, d], dtr[ids_k[l], k]> + bias[k, d])
    h_l = exp(dt_l A[k, d]) h_{l-1} + dt_l u_l B[ids_k[l], k],  y[ids_k[l], k, d] = <h_l, C[ids_k[l], k]> + D[k, d] u_l
The x_proj of the authors is a per-token linear map, so it is taken on the tokens in their own order (one matmul for
the four orders) and the kernel reads its rows along the scan order; dt_proj (rank R) is done inside the kernel.
The scan runs in float32 as two passes over chunks of T tokens (chunk end states from a zero state, carried across
chunks, then the chunks again from their true entry states) and also returns the sum over tokens of y (for the gating
of ShuffleAttn, an average pool).
"""
import math
import os

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _ld
    _log1p = _ld.log1p
except Exception:                                   # pragma: no cover
    _log1p = None


@triton.jit
def _softplus(x):
    # mamba_ssm: x <= 20 ? log1pf(expf(x)) : x
    return tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)


@triton.jit
def _nss_chunk(xc, xdbl, ids, wdt, dtb, A, Dp, hbuf, sbuf, y, ysum, L, T, NC,
               Di: tl.constexpr, K: tl.constexpr, R: tl.constexpr, RP: tl.constexpr, N: tl.constexpr,
               BD: tl.constexpr, PASS: tl.constexpr):
    c = tl.program_id(0)
    dblk = tl.program_id(1)
    bk = tl.program_id(2)
    b = bk // K
    k = bk % K
    d = dblk * BD + tl.arange(0, BD)
    n = tl.arange(0, N)
    r = tl.arange(0, RP)
    rm = r < R
    E: tl.constexpr = K * (R + 2 * N)
    kd = k * Di + d
    Wd = tl.load(wdt + kd[:, None] * R + r[None, :], mask=rm[None, :], other=0.0)
    bias = tl.load(dtb + kd)
    Aa = tl.load(A + kd[:, None] * N + n[None, :])
    Dd = tl.load(Dp + kd)
    soff = (bk * NC + c).to(tl.int64)
    hoff = (soff * Di + d[:, None]) * N + n[None, :]
    if PASS == 0:
        h = tl.zeros((BD, N), dtype=tl.float32)
        sdt = tl.zeros((BD,), dtype=tl.float32)
    else:
        h = tl.load(hbuf + hoff)
        acc = tl.zeros((BD,), dtype=tl.float32)
    l0 = c * T
    ibase = ids + k * L
    for i in range(0, T):
        l = l0 + i
        valid = l < L
        p = tl.load(ibase + tl.minimum(l, L - 1))
        row = b.to(tl.int64) * L + p
        u = tl.load(xc + row * Di + d).to(tl.float32)
        base = xdbl + row * E + k * (R + 2 * N)
        dtr = tl.load(base + r, mask=rm, other=0.0).to(tl.float32)
        Bv = tl.load(base + R + n).to(tl.float32)
        dt = tl.sum(Wd * dtr[None, :], axis=1) + bias
        dt = _softplus(dt)
        dt = tl.where(valid, dt, 0.0)
        dA = tl.exp(dt[:, None] * Aa)
        h = dA * h + (dt * u)[:, None] * Bv[None, :]
        if PASS == 0:
            sdt += dt
        else:
            Cv = tl.load(base + R + N + n).to(tl.float32)
            yv = tl.sum(h * Cv[None, :], axis=1) + Dd * u
            tl.store(y + row * (K * Di) + kd, yv.to(y.dtype.element_ty), mask=(d < Di) & valid)
            acc += tl.where(valid, yv, 0.0)
    if PASS == 0:
        tl.store(hbuf + hoff, h)
        tl.store(sbuf + soff * Di + d, sdt)
    else:
        tl.atomic_add(ysum + bk * Di + d, acc)


@triton.jit
def _nss_carry(hbuf, sbuf, A, NC, Di: tl.constexpr, K: tl.constexpr, N: tl.constexpr, BD: tl.constexpr):
    """Chunk end states (from zero) -> the state entering each chunk, in place: H_c = exp(A S_c) H_{c-1} + h_c."""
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


_DBG = bool(os.environ.get("MAIR_DBG"))
OVERRIDE = None                                     # (T, BD, num_warps) for sweeps


def _plan(L, Di, N):
    """(chunk length T, channels per program BD, warps): the fastest of a sweep at the 720p shapes (bench_scan.py)."""
    BD = 64 if Di % 64 == 0 else 32
    T = 256 if L <= 65536 else 512
    return T, BD, 1 if BD * N <= 128 else 2


def nss_scan_impl(xc, xdbl, ids, wdt, dtb, A, D, out_dtype=torch.float16):
    """xc (B, L, Di) tokens in map order, xdbl (B, L, K*(R+2N)), ids (K, L) int32 scan order, wdt (K, Di, R), dtb (K, Di),
    A (K, Di, N) (= -exp(A_logs)), D (K, Di) -> y (B, L, K, Di) (out_dtype), ysum (B, K, Di) float32."""
    B, L, Di = xc.shape
    K, _, R = wdt.shape
    N = A.shape[-1]
    T, BD, nw = OVERRIDE or _plan(L, Di, N)
    NC = -(-L // T)
    dev = xc.device
    hbuf = torch.empty(B * K * NC * Di * N, device=dev, dtype=torch.float32)
    sbuf = torch.empty(B * K * NC * Di, device=dev, dtype=torch.float32)
    y = torch.empty(B, L, K, Di, device=dev, dtype=out_dtype)
    ysum = torch.zeros(B, K, Di, device=dev, dtype=torch.float32)
    RP = max(2, triton.next_power_of_2(R))
    args = (xc.contiguous(), xdbl.contiguous(), ids, wdt, dtb, A, D, hbuf, sbuf, y, ysum, L, T, NC)
    grid = (NC, Di // BD, B * K)
    _nss_chunk[grid](*args, Di=Di, K=K, R=R, RP=RP, N=N, BD=BD, PASS=0, num_warps=nw)
    bdc = 8 if N <= 16 else 4
    _nss_carry[(Di // bdc, B * K)](hbuf, sbuf, A, NC, Di=Di, K=K, N=N, BD=bdc, num_warps=1)
    _nss_chunk[grid](*args, Di=Di, K=K, R=R, RP=RP, N=N, BD=BD, PASS=1, num_warps=nw)
    return y, ysum


@torch.library.custom_op("dbis_mair::nss_scan", mutates_args=())
def nss_scan_op(xc: torch.Tensor, xdbl: torch.Tensor, ids: torch.Tensor, wdt: torch.Tensor, dtb: torch.Tensor,
                A: torch.Tensor, D: torch.Tensor, half: bool) -> tuple[torch.Tensor, torch.Tensor]:
    out = nss_scan_impl(xc, xdbl, ids, wdt, dtb, A, D, torch.float16 if half else torch.float32)
    if _DBG:
        print("nss_scan", [(tuple(t.shape), t.stride(), str(t.dtype)[6:], round(float(t.double().sum()), 3))
                           for t in (xc, xdbl, ids, wdt, dtb, A, D) + tuple(out)], flush=True)
    return out


@nss_scan_op.register_fake
def _(xc, xdbl, ids, wdt, dtb, A, D, half):
    B, L, Di = xc.shape
    K = wdt.shape[0]
    return (xc.new_empty((B, L, K, Di), dtype=torch.float16 if half else torch.float32),
            xc.new_empty((B, K, Di), dtype=torch.float32))


SPLIT = os.environ.get("MAIR_SPLIT", "1") == "1"


@torch._dynamo.disable
def _nss_scan_eager(*a):
    return nss_scan_impl(*a[:7], torch.float16 if a[7] else torch.float32)


def nss_scan4(*a):
    """The op as torch.compile sees it: a graph break (SPLIT, the default: inductor compiles the parts between the scans;
    with the op inside one graph, inductor of torch 2.4 gave wrong outputs from the second call on) or the custom op."""
    return _nss_scan_eager(*a) if SPLIT else nss_scan_op(*a)


@triton.jit
def _gate_norm(y, g, z, w, bias, out, rows, L, zs, eps, Di: tl.constexpr, K: tl.constexpr, BR: tl.constexpr,
               BC: tl.constexpr):
    """out[r] = LayerNorm(sum_k y[r, k] * g[b, k]) * silu(z[r]) for BR rows r (b = r // L), float32 inside."""
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, BC)
    rm = r < rows
    cm = c < Di
    m = rm[:, None] & cm[None, :]
    r64 = r.to(tl.int64)
    b = r64 // L
    acc = tl.zeros((BR, BC), dtype=tl.float32)
    for k in range(K):
        yv = tl.load(y + (r64[:, None] * K + k) * Di + c[None, :], mask=m, other=0.0).to(tl.float32)
        gv = tl.load(g + (b[:, None] * K + k) * Di + c[None, :], mask=m, other=0.0)
        acc += yv * gv
    mean = tl.sum(acc, axis=1) / Di
    xc = tl.where(m, acc - mean[:, None], 0.0)
    var = tl.sum(xc * xc, axis=1) / Di
    o = xc * tl.rsqrt(var + eps)[:, None] * tl.load(w + c, mask=cm, other=0.0)[None, :] \
        + tl.load(bias + c, mask=cm, other=0.0)[None, :]
    zv = tl.load(z + r64[:, None] * zs + c[None, :], mask=m, other=0.0).to(tl.float32)
    o = o * zv * tl.sigmoid(zv)
    tl.store(out + r64[:, None] * Di + c[None, :], o.to(out.dtype.element_ty), mask=m)


@torch._dynamo.disable
def gate_norm(y, g, z, norm, out_dtype):
    """y (B, L, K, Di), g (B, K, Di) float32, z (B, H, W, Di) with unit stride in the channels -> (B, H, W, Di)."""
    B, L, K, Di = y.shape
    rows = B * L
    out = torch.empty(z.shape, device=y.device, dtype=out_dtype)
    BC = triton.next_power_of_2(Di)
    BR = max(1, 4096 // BC)
    _gate_norm[(triton.cdiv(rows, BR),)](y, g.contiguous(), z, norm.weight, norm.bias, out, rows, L, z.stride(-2),
                                         norm.eps, Di=Di, K=K, BR=BR, BC=BC, num_warps=4)
    return out
