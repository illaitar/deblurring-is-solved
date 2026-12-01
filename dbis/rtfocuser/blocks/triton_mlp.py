"""Triton kernels of dbisf-RT-Focuser for float16 channels_last maps (torch custom ops, so torch.compile keeps each one
as a single opaque kernel):

ld_item(x, ...)  one item of an LD_Block in one kernel: the depthwise k x k conv (+ bias, GELU, BN scale), the
                 sharpening 3x3 depthwise conv (BN folded), the identity and the constant (both BN shifts), then the
                 MLP 1x1 (C -> 4C) -> GELU -> 1x1 (4C -> C, the middle BN folded) -> GELU -> BN. The 4C-wide hidden map
                 and the residual sum never leave the chip.
mlp(a, b, ...)   the MLP of an XFuse block on gelu(a) (and gelu(b), the second half of the input channels: no concat),
                 a and b being the raw outputs of the convs before it (bias included); optional BN affine at the end.

Accumulation in float32, the hidden map rounded to float16 before the second 1x1 (as under the authors' autocast),
the output rounded to float16 once. Channel counts that are not powers of two are padded with zero weights (masked
loads and stores). Weights are prepared by prep_ld() / prep_mlp() (fast.py).
"""
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    AVAILABLE = True
except ImportError:            # pragma: no cover
    AVAILABLE = False


def _p2(n):
    return 1 << (int(n) - 1).bit_length()


def usable(x):
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16


def prep_ld(dw_w, dw_b, sh_w, sa, cst, w1, b1, w2, b2, s, t):
    """dw_w [C, 1, k, k], dw_b [C], sh_w [C, 1, 3, 3] (BN folded), sa, cst [C]; w1 [4C, C, 1, 1], b1 [4C];
    w2 [C, 4C, 1, 1] (middle BN folded), b2, s, t [C] -> the kernel's tensors (channels padded to a power of two)."""
    c, k = dw_w.shape[0], dw_w.shape[-1]
    cp = _p2(c)
    hid = w1.shape[0]

    def padc(v, n=cp):
        out = torch.zeros(*v.shape[:-1], n, device=v.device, dtype=torch.float32)
        out[..., :v.shape[-1]] = v.float()
        return out.contiguous()
    tdw = padc(dw_w.reshape(c, k * k).t())                       # [k*k, CP]
    tsh = padc(sh_w.reshape(c, 9).t())                           # [9, CP]
    W1 = torch.zeros(cp, hid, device=w1.device, dtype=torch.float16)
    W1[:c] = w1[:, :, 0, 0].t().half()
    W2 = torch.zeros(hid, cp, device=w2.device, dtype=torch.float16)
    W2[:, :c] = w2[:, :, 0, 0].t().half()
    return [tdw, padc(dw_b), tsh, padc(sa), padc(cst), W1.contiguous(), b1.float().contiguous(), W2.contiguous(),
            padc(b2), padc(s), padc(t)]


def prep_mlp(w1, b1, w2, b2, s, t, split):
    """w1 [HID, CA + CB, 1, 1] with CB = 0 or the second input's channels (split = CA), b1, w2 [CO, HID, 1, 1], b2, s,
    t [CO] -> tensors (channels padded)."""
    hid, cin = w1.shape[:2]
    co = w2.shape[0]
    ca = split
    cb = cin - ca
    cap, cbp, cop = _p2(ca), _p2(cb) if cb else 16, _p2(co)
    W1a = torch.zeros(cap, hid, device=w1.device, dtype=torch.float16)
    W1a[:ca] = w1[:, :ca, 0, 0].t().half()
    W1b = torch.zeros(cbp, hid, device=w1.device, dtype=torch.float16)
    if cb:
        W1b[:cb] = w1[:, ca:, 0, 0].t().half()
    W2 = torch.zeros(hid, cop, device=w2.device, dtype=torch.float16)
    W2[:, :co] = w2[:, :, 0, 0].t().half()

    def padc(v):
        out = torch.zeros(cop, device=v.device, dtype=torch.float32)
        out[:co] = v.float()
        return out
    return [W1a.contiguous(), W1b.contiguous(), b1.float().contiguous(), W2.contiguous(), padc(b2), padc(s), padc(t)]


if AVAILABLE:
    _SQ = 0.7071067811865476

    @triton.jit
    def _gelu(v):
        """Exact GELU, 0.5 v (1 + erf(v / sqrt 2)), with erf by Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7, far below
        float16 rounding; output max diff to libdevice erf 1.2e-4 after float16 rounding of a whole LD item), cheaper
        than libdevice's erf."""
        az = tl.abs(v) * 0.7071067811865476
        t = 1.0 / (1.0 + 0.3275911 * az)
        p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        q = 0.5 * p * tl.exp(-az * az)
        return v * tl.where(v >= 0, 1.0 - q, q)

    _LD_CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                   for m, nw, ns in ((32, 1, 1), (32, 2, 1), (64, 4, 1), (128, 4, 1), (64, 8, 1))]

    @triton.autotune(configs=_LD_CONFIGS, key=["C", "CP", "K", "HID"])
    @triton.jit
    def _ld_kernel(x_ptr, dw_ptr, dwb_ptr, sh_ptr, sa_ptr, cst_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, s_ptr, t_ptr,
                   y_ptr, M, H, W, C: tl.constexpr, CP: tl.constexpr, K: tl.constexpr, HID: tl.constexpr,
                   BH: tl.constexpr, BLOCK_M: tl.constexpr):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = tl.arange(0, CP)
        mm = offs_m < M
        mc = offs_c < C
        wq = offs_m % W
        hq = (offs_m // W) % H
        a = tl.zeros((BLOCK_M, CP), dtype=tl.float32)
        sh = tl.zeros((BLOCK_M, CP), dtype=tl.float32)
        R: tl.constexpr = K // 2
        for ky in tl.static_range(K):
            ih = hq + (ky - R)
            vy = mm & (ih >= 0) & (ih < H)
            for kx in tl.static_range(K):
                iw = wq + (kx - R)
                v = vy & (iw >= 0) & (iw < W)
                src = offs_m + ((ky - R) * W + (kx - R))
                xt = tl.load(x_ptr + src[:, None] * C + offs_c[None, :], mask=v[:, None] & mc[None, :],
                             other=0.0).to(tl.float32)
                a += xt * tl.load(dw_ptr + (ky * K + kx) * CP + offs_c)[None, :]
                if (ky - R) * (ky - R) <= 1 and (kx - R) * (kx - R) <= 1:
                    sh += xt * tl.load(sh_ptr + ((ky - R + 1) * 3 + (kx - R + 1)) * CP + offs_c)[None, :]
        io = offs_m[:, None] * C + offs_c[None, :]
        iom = mm[:, None] & mc[None, :]
        x0 = tl.load(x_ptr + io, mask=iom, other=0.0).to(tl.float32)
        u = _gelu(a + tl.load(dwb_ptr + offs_c)[None, :]) * tl.load(sa_ptr + offs_c)[None, :] + sh + x0 \
            + tl.load(cst_ptr + offs_c)[None, :]
        u16 = u.to(tl.float16)
        acc = tl.zeros((BLOCK_M, CP), dtype=tl.float32)
        offs_h = tl.arange(0, BH)
        for j in tl.static_range(0, HID, BH):
            w1 = tl.load(w1_ptr + offs_c[:, None] * HID + (j + offs_h)[None, :])
            h = tl.dot(u16, w1) + tl.load(b1_ptr + j + offs_h)[None, :]
            h = _gelu(h).to(tl.float16)
            w2 = tl.load(w2_ptr + (j + offs_h)[:, None] * CP + offs_c[None, :])
            acc = tl.dot(h, w2, acc)
        y = _gelu(acc + tl.load(b2_ptr + offs_c)[None, :]) * tl.load(s_ptr + offs_c)[None, :] \
            + tl.load(t_ptr + offs_c)[None, :]
        tl.store(y_ptr + io, y.to(tl.float16), mask=iom)

    _MLP_CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                    for m, nw, ns in ((32, 1, 1), (32, 2, 1), (64, 4, 1), (128, 4, 1), (128, 8, 1))]

    @triton.autotune(configs=_MLP_CONFIGS, key=["CA", "CB", "CO", "HID", "AFFINE"])
    @triton.jit
    def _mlp_kernel(a_ptr, b_ptr, w1a_ptr, w1b_ptr, b1_ptr, w2_ptr, b2_ptr, s_ptr, t_ptr, y_ptr, M,
                    CA: tl.constexpr, CAP: tl.constexpr, CB: tl.constexpr, CBP: tl.constexpr, CO: tl.constexpr,
                    COP: tl.constexpr, HID: tl.constexpr, BH: tl.constexpr, AFFINE: tl.constexpr,
                    BLOCK_M: tl.constexpr):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mm = offs_m < M
        oa = tl.arange(0, CAP)
        xa = tl.load(a_ptr + offs_m[:, None] * CA + oa[None, :], mask=mm[:, None] & (oa < CA)[None, :], other=0.0)
        xa = _gelu(xa.to(tl.float32)).to(tl.float16)
        if CB > 0:
            ob = tl.arange(0, CBP)
            xb = tl.load(b_ptr + offs_m[:, None] * CB + ob[None, :], mask=mm[:, None] & (ob < CB)[None, :],
                         other=0.0)
            xb = _gelu(xb.to(tl.float32)).to(tl.float16)
        oc = tl.arange(0, COP)
        acc = tl.zeros((BLOCK_M, COP), dtype=tl.float32)
        offs_h = tl.arange(0, BH)
        for j in tl.static_range(0, HID, BH):
            h = tl.dot(xa, tl.load(w1a_ptr + oa[:, None] * HID + (j + offs_h)[None, :]))
            if CB > 0:
                h = tl.dot(xb, tl.load(w1b_ptr + ob[:, None] * HID + (j + offs_h)[None, :]), h)
            h = _gelu(h + tl.load(b1_ptr + j + offs_h)[None, :]).to(tl.float16)
            acc = tl.dot(h, tl.load(w2_ptr + (j + offs_h)[:, None] * COP + oc[None, :]), acc)
        y = _gelu(acc + tl.load(b2_ptr + oc)[None, :])
        if AFFINE:
            y = y * tl.load(s_ptr + oc)[None, :] + tl.load(t_ptr + oc)[None, :]
        tl.store(y_ptr + offs_m[:, None] * CO + oc[None, :], y.to(tl.float16), mask=mm[:, None] & (oc < CO)[None, :])


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_rtfocuser::ld_item", mutates_args=())
def ld_item(x: torch.Tensor, dw: torch.Tensor, dwb: torch.Tensor, sh: torch.Tensor, sa: torch.Tensor,
            cst: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
            s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    n, c, h, w = x.shape
    x = _cl(x)
    y = torch.empty_like(x, memory_format=torch.channels_last)
    m = n * h * w
    k = int(round(dw.shape[0] ** 0.5))
    hid = w1.shape[1]
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)  # noqa: E731
    _ld_kernel[grid](x, dw, dwb, sh, sa, cst, w1, b1, w2, b2, s, t, y, m, h, w, C=c, CP=w1.shape[0], K=k, HID=hid,
                     BH=min(64, hid))
    return y


@ld_item.register_fake
def _(x, dw, dwb, sh, sa, cst, w1, b1, w2, b2, s, t):
    return torch.empty_like(x, memory_format=torch.channels_last)


@torch.library.custom_op("dbis_rtfocuser::mlp", mutates_args=())
def mlp(a: torch.Tensor, b: Optional[torch.Tensor], w1a: torch.Tensor, w1b: torch.Tensor, b1: torch.Tensor,
        w2: torch.Tensor, b2: torch.Tensor, s: torch.Tensor, t: torch.Tensor, co: int, affine: bool) -> torch.Tensor:
    n, ca, h, w = a.shape
    a = _cl(a)
    cb = 0
    if b is not None:
        b = _cl(b)
        cb = b.shape[1]
    y = torch.empty((n, co, h, w), device=a.device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * w
    hid = w1a.shape[1]
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)  # noqa: E731
    _mlp_kernel[grid](a, b if b is not None else a, w1a, w1b, b1, w2, b2, s, t, y, m, CA=ca, CAP=w1a.shape[0],
                      CB=cb, CBP=w1b.shape[0], CO=co, COP=w2.shape[1], HID=hid, BH=min(64, hid), AFFINE=affine)
    return y


@mlp.register_fake
def _(a, b, w1a, w1b, b1, w2, b2, s, t, co, affine):
    n, _, h, w = a.shape
    return torch.empty((n, co, h, w), device=a.device, dtype=torch.float16, memory_format=torch.channels_last)
