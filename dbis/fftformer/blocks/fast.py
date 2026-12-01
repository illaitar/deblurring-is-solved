"""dbisf-FFTformer: the same network, run in float16 with Triton kernels for its frequency parts (fast=True of
FFTformer). Every 8x8-patch spectral operation becomes a small matrix product on the tensor cores:

  DFFN  irfft2(rfft2(x) * W) per channel is linear in the 64 values of a patch: one 64x64 matrix per channel
        (computed once from the authors' filter with the same FFT calls, in float64), applied by `patch_mat`.
  FSAS  irfft2(rfft2(q) * rfft2(k)) is the circular convolution of q and k in each patch: `fsas_cconv` takes the
        discrete Fourier transform of both as products with the 64x64 cosine and sine tables, multiplies the spectra
        in float32 and transforms back (TF32), with the depthwise 3x3 conv that makes q and k fused in front.
  The LayerNorm of FSAS and the product with v (its depthwise conv fused) are one kernel (`ln`), the depthwise
  conv and GELU gate of DFFN another (`dw_gate`), the pre-norms `ln` too; their scale and shift are folded into the
  next 1x1 conv, whose bias is added inside the kernel that reads its output. 1x1 convs are matrix products (the
  residual added in the same call), Fuse's second conv and its split-and-add one conv. Activations are float16,
  statistics and accumulations float32. Offsets are int32: one map of a call holds fewer than 2^31 values.
"""
import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_W = (4, 8)
INV16 = os.environ.get("DBISF_INV16", "1") == "1"     # FSAS inverse transform in float16 (scaled)


# ------------------------------------------------------------------------------------------------ kernels
@triton.autotune(configs=[triton.Config({"BP": bp}, num_warps=w) for bp in (16, 32, 64) for w in _W],
                 key=["C"])
@triton.jit
def _patch_mat_k(x_ptr, m_ptr, mb_ptr, y_ptr, C, H, W, BP: tl.constexpr):
    """y[b, c, patch] = x[b, c, patch] @ M[c] (64 x 64) + mb[c] (the bias of x through M), 8x8 patches; one program:
    BP patches of a row of patches."""
    pid = tl.program_id(0)
    c = pid % C
    ph = tl.program_id(1)
    pw = tl.program_id(2) * BP + tl.arange(0, BP)[:, None]
    t = tl.arange(0, 64)[None, :]
    row = ph * 8 + t // 8
    col = pw * 8 + t % 8
    mask = col < W
    off = pid * H * W + row * W + col
    x = tl.load(x_ptr + off, mask=mask, other=0.0)
    tt = tl.arange(0, 64)
    m = tl.load(m_ptr + c * 4096 + tt[:, None] * 64 + tt[None, :])
    y = tl.dot(x, m) + tl.load(mb_ptr + c * 64 + t)
    tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.autotune(configs=[triton.Config({"BP": bp}, num_warps=w) for bp in (16, 32) for w in _W],
                 key=["C2", "INV16", "TAPS"])
@triton.jit
def _fsas_cconv_k(a_ptr, ab_ptr, w_ptr, cs_ptr, sn_ptr, cs32_ptr, sn32_ptr, o_ptr, C2, H, W,
                  BP: tl.constexpr, INV16: tl.constexpr, TAPS: tl.constexpr):
    """o[b, c] = circular convolution in every 8x8 patch of q = dw(a[b, c] + ab[c]) and k = dw(a[b, C2 + c] +
    ab[C2 + c]) (dw: the 3x3 depthwise conv, zero padding), = irfft2(rfft2(q) * rfft2(k)) of the authors.
    a: [B, 3 C2, H, W], the 1x1 conv's output without its bias ab. TAPS=0: a is already dw's output (q, k loaded)."""
    pid = tl.program_id(0)
    b = pid // C2
    c = pid % C2
    ph = tl.program_id(1)
    pw = tl.program_id(2) * BP + tl.arange(0, BP)[:, None]
    t = tl.arange(0, 64)[None, :]
    row = ph * 8 + t // 8
    col = pw * 8 + t % 8
    mask = col < W
    HW = H * W
    qb = a_ptr + (b * 3 * C2 + c) * HW
    kb = qb + C2 * HW
    bq = tl.load(ab_ptr + c).to(tl.float32)
    bk = tl.load(ab_ptr + C2 + c).to(tl.float32)
    if TAPS:
        q = tl.zeros([BP, 64], dtype=tl.float32)
        k = tl.zeros([BP, 64], dtype=tl.float32)
        for dy in tl.static_range(3):
            for dx in tl.static_range(3):
                r = row + (dy - 1)
                cc = col + (dx - 1)
                m = mask & (r >= 0) & (r < H) & (cc >= 0) & (cc < W)
                off = r * W + cc
                wq = tl.load(w_ptr + c * 9 + dy * 3 + dx)
                wk = tl.load(w_ptr + (C2 + c) * 9 + dy * 3 + dx)
                q += tl.where(m, tl.load(qb + off, mask=m, other=0.0).to(tl.float32) + bq, 0.0) * wq
                k += tl.where(m, tl.load(kb + off, mask=m, other=0.0).to(tl.float32) + bk, 0.0) * wk
        q16 = q.to(tl.float16)
        k16 = k.to(tl.float16)
    else:
        q16 = tl.load(qb + row * W + col, mask=mask, other=0.0).to(tl.float16)
        k16 = tl.load(kb + row * W + col, mask=mask, other=0.0).to(tl.float16)
    tt = tl.arange(0, 64)
    moff = tt[:, None] * 64 + tt[None, :]
    cs = tl.load(cs_ptr + moff)
    sn = tl.load(sn_ptr + moff)
    qr = tl.dot(q16, cs)
    qi = tl.dot(q16, sn)
    kr = tl.dot(k16, cs)
    ki = tl.dot(k16, sn)
    pr = qr * kr - qi * ki                 # Q = qr - i qi, K = kr - i ki: QK = pr - i pi
    pi = qr * ki + qi * kr
    if INV16:     # the spectrum of every patch scaled to |max| = 1, so float16 (same mantissa as TF32) cannot overflow
        s = tl.maximum(tl.maximum(tl.max(tl.abs(pr), axis=1), tl.max(tl.abs(pi), axis=1)), 1e-30)[:, None]
        o = (tl.dot((pr / s).to(tl.float16), cs) + tl.dot((pi / s).to(tl.float16), sn)) * (s * (1.0 / 64.0))
    else:
        cs32 = tl.load(cs32_ptr + moff)
        sn32 = tl.load(sn32_ptr + moff)
        o = (tl.dot(pr, cs32, input_precision="tf32") + tl.dot(pi, sn32, input_precision="tf32")) * (1.0 / 64.0)
    tl.store(o_ptr + (b * C2 + c) * HW + row * W + col, o.to(o_ptr.dtype.element_ty), mask=mask)


@triton.autotune(configs=[triton.Config({"BX": bx, "CB": cb}, num_warps=w) for bx in (64, 128, 256) for cb in (8, 16)
                          for w in _W], key=["C", "HAS_V", "HAS_AFF", "TAPS"])
@triton.jit
def _ln_k(x_ptr, a_ptr, ab_ptr, w_ptr, g_ptr, bt_ptr, y_ptr, C, H, W, VOFF, VSTRIDE,
          BX: tl.constexpr, CB: tl.constexpr, HAS_V: tl.constexpr, HAS_AFF: tl.constexpr, TAPS: tl.constexpr):
    """Channel LayerNorm (eps 1e-5) of x [B, C, H, W] at every pixel, float32 statistics (mean, then the mean
    squared deviation, as the authors); with HAS_AFF the scale g and shift bt; with HAS_V times v = dw(a[b, VOFF + c] +
    ab[VOFF + c]) (3x3 depthwise, zero padding; a has VSTRIDE channels). One program: one row, BX columns, the
    channels in chunks of CB."""
    r = tl.program_id(0)
    xs = tl.program_id(1) * BX + tl.arange(0, BX)[None, :]
    b = tl.program_id(2)
    HW = H * W
    mx = xs < W
    xb = x_ptr + b * C * HW + r * W
    s = tl.zeros([BX], dtype=tl.float32)
    for c0 in range(0, C, CB):
        ch = c0 + tl.arange(0, CB)[:, None]
        s += tl.sum(tl.load(xb + ch * HW + xs, mask=mx & (ch < C), other=0.0).to(tl.float32), axis=0)
    mean = (s / C)[None, :]
    s = tl.zeros([BX], dtype=tl.float32)
    for c0 in range(0, C, CB):
        ch = c0 + tl.arange(0, CB)[:, None]
        m = mx & (ch < C)
        d = tl.where(m, tl.load(xb + ch * HW + xs, mask=m, other=0.0).to(tl.float32) - mean, 0.0)
        s += tl.sum(d * d, axis=0)
    rstd = tl.rsqrt(s / C + 1e-5)[None, :]
    yb = y_ptr + b * C * HW + r * W
    vb = a_ptr + (b * VSTRIDE + VOFF) * HW
    for c0 in range(0, C, CB):
        ch = c0 + tl.arange(0, CB)[:, None]
        mc = ch < C
        m = mx & mc
        y = (tl.load(xb + ch * HW + xs, mask=m, other=0.0).to(tl.float32) - mean) * rstd
        if HAS_AFF:
            y = y * tl.load(g_ptr + ch, mask=mc, other=0.0) + tl.load(bt_ptr + ch, mask=mc, other=0.0)
        if HAS_V and not TAPS:                              # a is dw's output: v loaded
            y = y * tl.load(vb + ch * HW + r * W + xs, mask=m, other=0.0).to(tl.float32)
        if HAS_V and TAPS:
            bv = tl.load(ab_ptr + VOFF + ch, mask=mc, other=0.0).to(tl.float32)
            v = tl.zeros([CB, BX], dtype=tl.float32)
            for dy in tl.static_range(3):
                for dx in tl.static_range(3):
                    rr = r + (dy - 1)
                    cc = xs + (dx - 1)
                    mm = m & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
                    wv = tl.load(w_ptr + (VOFF + ch) * 9 + dy * 3 + dx, mask=mc, other=0.0)
                    v += tl.where(mm, tl.load(vb + ch * HW + rr * W + cc, mask=mm, other=0.0).to(tl.float32) + bv,
                                  0.0) * wv
            y = y * v
        tl.store(yb + ch * HW + xs, y.to(y_ptr.dtype.element_ty), mask=m)


@triton.autotune(configs=[triton.Config({"BH": bh, "BW": bw}, num_warps=w)
                          for bh, bw in ((8, 64), (16, 64), (4, 128), (8, 128), (16, 32)) for w in _W],
                 key=["Ch"])
@triton.jit
def _dw_gate_k(x_ptr, w_ptr, y_ptr, Ch, H, W, BH: tl.constexpr, BW: tl.constexpr):
    """y[b, c] = gelu(dw(x)[b, c]) * dw(x)[b, Ch + c]: DFFN's 3x3 depthwise conv (zero padding) and gate."""
    pid = tl.program_id(0)
    b = pid // Ch
    c = pid % Ch
    rows = tl.program_id(1) * BH + tl.arange(0, BH)[:, None]
    cols = tl.program_id(2) * BW + tl.arange(0, BW)[None, :]
    HW = H * W
    x1 = x_ptr + (b * 2 * Ch + c) * HW
    x2 = x1 + Ch * HW
    a1 = tl.zeros([BH, BW], dtype=tl.float32)
    a2 = tl.zeros([BH, BW], dtype=tl.float32)
    for dy in tl.static_range(3):
        for dx in tl.static_range(3):
            r = rows + (dy - 1)
            cc = cols + (dx - 1)
            m = (r >= 0) & (r < H) & (cc >= 0) & (cc < W)
            off = r * W + cc
            a1 += tl.load(x1 + off, mask=m, other=0.0).to(tl.float32) * tl.load(w_ptr + c * 9 + dy * 3 + dx)
            a2 += tl.load(x2 + off, mask=m, other=0.0).to(tl.float32) * tl.load(w_ptr + (Ch + c) * 9 + dy * 3 + dx)
    g = 0.5 * a1 * (1.0 + tl.math.erf(a1 * 0.7071067811865476)) * a2
    mo = (rows < H) & (cols < W)
    tl.store(y_ptr + (b * Ch + c) * HW + rows * W + cols, g.to(y_ptr.dtype.element_ty), mask=mo)


# ------------------------------------------------------------------------------------------------ wrappers
def _i32(*ts):
    for t in ts:
        if t.numel() >= 2 ** 31:
            raise ValueError(f"dbisf-FFTformer kernels use int32 offsets: a map of {t.numel()} values is too large "
                             "(restore with a smaller batch or tiles)")


def patch_mat(x, m, mb):
    B, C, H, W = x.shape
    _i32(x)
    y = torch.empty_like(x)
    _patch_mat_k[lambda meta: (B * C, H // 8, triton.cdiv(W // 8, meta["BP"]))](x, m, mb, y, C, H, W)
    return y


def fsas_cconv(a, ab, w, tabs, out_dtype=torch.float32, inv16=INV16, taps=True):
    B, C6, H, W = a.shape
    C2 = C6 // 3
    _i32(a)
    o = torch.empty((B, C2, H, W), device=a.device, dtype=out_dtype)
    _fsas_cconv_k[lambda meta: (B * C2, H // 8, triton.cdiv(W // 8, meta["BP"]))](a, ab, w, *tabs, o, C2, H, W, INV16=inv16,
                                                                                   TAPS=taps)
    return o


def ln(x, g=None, bt=None, a=None, ab=None, w=None, voff=0, out_dtype=torch.float16, taps=True):
    """Channel LayerNorm of x (affine g, bt if given), times dw(a[:, voff:voff + C] + ab) if a is given."""
    B, C, H, W = x.shape
    _i32(x)
    y = torch.empty((B, C, H, W), device=x.device, dtype=out_dtype)
    _ln_k[lambda meta: (H, triton.cdiv(W, meta["BX"]), B)](
        x, a if a is not None else x, ab if ab is not None else x, w if w is not None else x,
        g if g is not None else x, bt if bt is not None else x, y, C, H, W, voff,
        a.shape[1] if a is not None else 0, HAS_V=a is not None, HAS_AFF=g is not None, TAPS=taps)
    return y


def dw_gate(x, w):
    B, C2, H, W = x.shape
    _i32(x)
    y = torch.empty((B, C2 // 2, H, W), device=x.device, dtype=x.dtype)
    _dw_gate_k[lambda meta: (B * (C2 // 2), triton.cdiv(H, meta["BH"]), triton.cdiv(W, meta["BW"]))](
        x, w, y, C2 // 2, H, W)
    return y


def conv1x1(x, w, b=None, res=None):
    """1x1 conv as a matrix product: w [Cout, Cin] @ x [B, Cin, H W] (+ b) (+ res, the residual, in the same call)."""
    B, C, H, W = x.shape
    xf = x.view(B, C, H * W)
    if B == 1:
        if res is not None:
            y = torch.addmm(res.view(-1, H * W), w, xf[0])
            return (y if b is None else y + b[:, None]).view(1, -1, H, W)
        y = torch.addmm(b[:, None], w, xf[0]) if b is not None else torch.mm(w, xf[0])
        return y.view(1, -1, H, W)
    y = torch.matmul(w, xf)
    if b is not None:
        y = y + b[:, None]
    if res is not None:
        y = y + res.view(B, -1, H * W)
    return y.view(B, -1, H, W)


# ------------------------------------------------------------------------------------------------ setup
def dft_tables(device):
    """cos / sin of 2 pi (u x + v y) / 8 over the 64 pixels x the 64 frequencies of an 8x8 patch (symmetric)."""
    i = torch.arange(64, device=device, dtype=torch.float64)
    th = 2 * math.pi * ((i // 8)[:, None] * (i // 8)[None, :] + (i % 8)[:, None] * (i % 8)[None, :]) / 8
    cs, sn = torch.cos(th), torch.sin(th)
    return (cs.half().contiguous(), sn.half().contiguous(), cs.float().contiguous(), sn.float().contiguous())


def dffn_matrices(fft):
    """The authors' x -> irfft2(rfft2(x) * fft) of DFFN on one 8x8 patch, as 64x64 matrices [C, in, out] (float64,
    the same FFT calls on the unit patches)."""
    c = fft.shape[0]
    e = torch.eye(64, device=fft.device, dtype=torch.float64).view(64, 1, 8, 8)
    y = torch.fft.irfft2(torch.fft.rfft2(e) * fft.double().view(1, c, 8, 5), s=(8, 8))       # [in, C, 8, 8]
    return y.permute(1, 0, 2, 3).reshape(c, 64, 64)


def _f16(t):
    return t.detach().to(torch.float16).contiguous()


def _f32(t):
    return t.detach().float().contiguous()


def prep_block(blk):
    """Float16 (folded) copies of a TransformerBlock's weights as non-persistent buffers (f_*)."""
    def put(name, t):
        blk.register_buffer(name, t, persistent=False)
    if blk.att:
        put("f_n1_g", _f32(blk.norm1.body.weight))
        put("f_n1_b", _f32(blk.norm1.body.bias))
        put("f_th_w", _f16(blk.attn.to_hidden.weight[:, :, 0, 0]))
        put("f_dw4", _f16(blk.attn.to_hidden_dw.weight))
        put("f_n_g", _f32(blk.attn.norm.body.weight))
        put("f_n_b", _f32(blk.attn.norm.body.bias))
        put("f_po_w", _f16(blk.attn.project_out.weight[:, :, 0, 0]))
    g, bt = blk.norm2.body.weight.double(), blk.norm2.body.bias.double()
    w = blk.ffn.project_in.weight.double()[:, :, 0, 0]
    m = dffn_matrices(blk.ffn.fft.detach())
    put("f_pi_w", _f16(w * g[None, :]))
    put("f_m", _f16(m))
    put("f_mb", _f32((w @ bt)[:, None] * m.sum(1)))         # the folded bias, constant on a patch, through M
    put("f_fdw_w", _f32(blk.ffn.dwconv.weight.view(-1)))
    put("f_fo_w", _f16(blk.ffn.project_out.weight[:, :, 0, 0]))


def block(blk, x, tabs, o_dtype=torch.float32):
    if blk.att:
        a = conv1x1(ln(x, blk.f_n1_g, blk.f_n1_b), blk.f_th_w)
        a = F.conv2d(a, blk.f_dw4, None, 1, 1, 1, a.shape[1])          # cuDNN depthwise 3x3 (q, k, v)
        o = fsas_cconv(a, a, a, tabs, o_dtype, taps=False)
        y = ln(o, blk.f_n_g, blk.f_n_b, a=a, voff=2 * o.shape[1], taps=False)
        x = conv1x1(y, blk.f_po_w, res=x)
    a = conv1x1(ln(x), blk.f_pi_w)
    return conv1x1(dw_gate(patch_mat(a, blk.f_m, blk.f_mb), blk.f_fdw_w), blk.f_fo_w, res=x)


def prep_fuse(fu):
    n = fu.n_feat
    fu.register_buffer("f_c1_w", _f16(fu.conv.weight[:, :, 0, 0]), persistent=False)
    fu.register_buffer("f_c1_b", _f16(fu.conv.bias), persistent=False)
    w2, b2 = fu.conv2.weight.double()[:, :, 0, 0], fu.conv2.bias.double()
    fu.register_buffer("f_c2_w", _f16(w2[:n] + w2[n:]), persistent=False)       # split + add folded
    fu.register_buffer("f_c2_b", _f16(b2[:n] + b2[n:]), persistent=False)
    prep_block(fu.att_channel)


def fuse(fu, enc, dnc, tabs, o_dtype=torch.float32):
    x = conv1x1(torch.cat((enc, dnc), dim=1), fu.f_c1_w, fu.f_c1_b)
    return conv1x1(block(fu.att_channel, x, tabs, o_dtype), fu.f_c2_w, fu.f_c2_b)


def prep_conv(m):
    """A 3x3 conv (no bias) of patch_embed / Downsample / Upsample / output: its float16 weight."""
    m.register_buffer("f_w", _f16(m.weight), persistent=False)


def conv3(m, x):
    return F.conv2d(x, m.f_w, None, 1, 1)
