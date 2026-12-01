"""dbisf kernels of MISCFilter (Triton, registered as torch custom ops so that torch.compile keeps them as they are).

misc_filter(src, heads, bias) -> (B, 3, H, W) float32: the motion-adaptive separable kernel of blocks/misc_kernel.py
    (the authors' CuPy kernel kernel_Kernel_updateOutput: the same index arithmetic, clamping and bilinear weights),
    with the softmax of the weight logits, the normalising channel and the bias of net.py _scale fused into it:
        w = softmax(logits); acc_c = sum_k w_k v_fy h_fx bilinear_c(k); norm = the same sum for a channel of ones
        out_c = acc_c / (norm if |norm| >= 0.01 else 1) + bias_c
    The channel of ones of the authors' padded input samples to (wl + wr)(wt + wb) (1 inside the frame, 2 or 4 where
    the clamping folds both corners onto the border pixel), so it is computed from the weights instead of gathered.
    The softmax denominator cancels in acc / norm, but not in the |norm| < 0.01 test, so both sums are divided by it.
    src: the replicate-padded image (B, 3, H + 6, W + 6) float32; heads: (B, >= 161, H, W) any strides and float type,
    channels [0:49] weight logits, [49:98] offset_x (alpha), [98:147] offset_y (beta), [147:154] vertical (posx),
    [154:161] horizontal (posy); bias (B, 3, H, W).
warp_blend(feat, flow, mask) -> mask * warp(feat, flow) + (1 - mask) * warp(feat, -flow), flow_warp of
    blocks/stages.py (grid_sample, bilinear, zero padding, align_corners=True) for both signs and the blend in one pass;
    coordinates and weights in float32, the output in the dtype of feat (channels-last or NCHW strides).
"""
import torch

import triton
import triton.language as tl

K = 7
KK = K * K


@triton.jit
def _misc_kernel(src_ptr, hd_ptr, b_ptr, o_ptr, H, W, Hp, Wp,
                 shb, shc, shh, shw, sbb, sbc, sbh, sbw,
                 KS: tl.constexpr, BLOCK: tl.constexpr):
    pid, b = tl.program_id(0), tl.program_id(1)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    valid = p < H * W
    y = p // W
    x = p % W
    hb = hd_ptr + b * shb + y * shh + x * shw
    KK2: tl.constexpr = KS * KS
    HALF: tl.constexpr = (KS - 1) // 2
    m = tl.full([BLOCK], -float("inf"), tl.float32)
    for k in range(KK2):
        m = tl.maximum(m, tl.load(hb + k * shc, mask=valid, other=0.0).to(tl.float32))
    s = tl.zeros([BLOCK], tl.float32)
    a0 = tl.zeros([BLOCK], tl.float32)
    a1 = tl.zeros([BLOCK], tl.float32)
    a2 = tl.zeros([BLOCK], tl.float32)
    an = tl.zeros([BLOCK], tl.float32)
    xf = x.to(tl.float32)
    yf = y.to(tl.float32)
    plane = Hp * Wp
    sb = src_ptr + b * 3 * plane
    for fy in range(KS):
        vy = tl.load(hb + (3 * KK2 + fy) * shc, mask=valid, other=0.0).to(tl.float32)
        for fx in range(KS):
            k = fy * KS + fx
            hx = tl.load(hb + (3 * KK2 + KS + fx) * shc, mask=valid, other=0.0).to(tl.float32)
            e = tl.exp(tl.load(hb + k * shc, mask=valid, other=0.0).to(tl.float32) - m)
            s += e
            ox = tl.load(hb + (KK2 + k) * shc, mask=valid, other=0.0).to(tl.float32)
            oy = tl.load(hb + (2 * KK2 + k) * shc, mask=valid, other=0.0).to(tl.float32)
            px_raw = oy + xf + (fx - HALF + 1)
            py_raw = ox + yf + (fy - HALF + 1)
            px = tl.minimum(tl.maximum(px_raw, 0.0), Wp - 1.0)
            py = tl.minimum(tl.maximum(py_raw, 0.0), Hp - 1.0)
            left = tl.floor(px_raw).to(tl.int32)
            top = tl.floor(py_raw).to(tl.int32)
            right = tl.minimum(tl.maximum(left + 1, 0), Wp - 1)
            bottom = tl.minimum(tl.maximum(top + 1, 0), Hp - 1)
            left = tl.minimum(tl.maximum(left, 0), Wp - 1)
            top = tl.minimum(tl.maximum(top, 0), Hp - 1)
            wl = 1.0 + (left.to(tl.float32) - px)
            wr = 1.0 - (right.to(tl.float32) - px)
            wt = 1.0 + (top.to(tl.float32) - py)
            wb = 1.0 - (bottom.to(tl.float32) - py)
            g = vy * hx * e
            w_tl = wl * wt
            w_tr = wr * wt
            w_bl = wl * wb
            w_br = wr * wb
            i_tl = top * Wp + left
            i_tr = top * Wp + right
            i_bl = bottom * Wp + left
            i_br = bottom * Wp + right
            c0 = sb
            v0 = (tl.load(c0 + i_tl, mask=valid, other=0.0) * w_tl + tl.load(c0 + i_tr, mask=valid, other=0.0) * w_tr
                  + tl.load(c0 + i_bl, mask=valid, other=0.0) * w_bl + tl.load(c0 + i_br, mask=valid, other=0.0) * w_br)
            c1 = sb + plane
            v1 = (tl.load(c1 + i_tl, mask=valid, other=0.0) * w_tl + tl.load(c1 + i_tr, mask=valid, other=0.0) * w_tr
                  + tl.load(c1 + i_bl, mask=valid, other=0.0) * w_bl + tl.load(c1 + i_br, mask=valid, other=0.0) * w_br)
            c2 = sb + 2 * plane
            v2 = (tl.load(c2 + i_tl, mask=valid, other=0.0) * w_tl + tl.load(c2 + i_tr, mask=valid, other=0.0) * w_tr
                  + tl.load(c2 + i_bl, mask=valid, other=0.0) * w_bl + tl.load(c2 + i_br, mask=valid, other=0.0) * w_br)
            vn = w_tl + w_tr + w_bl + w_br
            a0 += v0 * g
            a1 += v1 * g
            a2 += v2 * g
            an += vn * g
    a0 = a0 / s
    a1 = a1 / s
    a2 = a2 / s
    an = an / s
    an = tl.where(tl.abs(an) < 0.01, 1.0, an)
    bb = b_ptr + b * sbb + y * sbh + x * sbw
    ob = o_ptr + b * 3 * H * W + p
    tl.store(ob, a0 / an + tl.load(bb, mask=valid, other=0.0).to(tl.float32), mask=valid)
    tl.store(ob + H * W, a1 / an + tl.load(bb + sbc, mask=valid, other=0.0).to(tl.float32), mask=valid)
    tl.store(ob + 2 * H * W, a2 / an + tl.load(bb + 2 * sbc, mask=valid, other=0.0).to(tl.float32), mask=valid)


@torch.library.custom_op("dbis_miscfilter::misc_filter", mutates_args=())
def misc_filter(src: torch.Tensor, heads: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    src = src.float().contiguous()
    B, _, Hp, Wp = src.shape
    H, W = heads.shape[-2:]
    out = torch.empty(B, 3, H, W, device=src.device, dtype=torch.float32)
    BLOCK = 128
    _misc_kernel[(triton.cdiv(H * W, BLOCK), B)](src, heads, bias, out, H, W, Hp, Wp, *heads.stride(), *bias.stride(),
                                                 KS=K, BLOCK=BLOCK, num_warps=4)
    return out


@misc_filter.register_fake
def _(src, heads, bias):
    return torch.empty(src.shape[0], 3, *heads.shape[-2:], device=src.device, dtype=torch.float32)


@triton.jit
def _warp_kernel(f_ptr, fl_ptr, m_ptr, o_ptr, C, H, W,
                 sfb, sfc, sfh, sfw, sob, soc, soh, sow, slb, slc, slh, slw, smb, smh, smw,
                 BLOCK: tl.constexpr):
    pid, b = tl.program_id(0), tl.program_id(1)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    valid = p < H * W
    y = p // W
    x = p % W
    flb = fl_ptr + b * slb + y * slh + x * slw
    dx = tl.load(flb, mask=valid, other=0.0).to(tl.float32)
    dy = tl.load(flb + slc, mask=valid, other=0.0).to(tl.float32)
    mk = tl.load(m_ptr + b * smb + y * smh + x * smw, mask=valid, other=0.0).to(tl.float32)
    xf = x.to(tl.float32)
    yf = y.to(tl.float32)
    sx = 2.0 / tl.maximum(W - 1, 1).to(tl.float32)
    sy = 2.0 / tl.maximum(H - 1, 1).to(tl.float32)
    hx = 0.5 * (W - 1).to(tl.float32)
    hy = 0.5 * (H - 1).to(tl.float32)
    # grid_sample(align_corners=True): normalise as flow_warp does, then unnormalise as grid_sample does
    ix0 = ((xf + dx) * sx - 1.0 + 1.0) * hx
    iy0 = ((yf + dy) * sy - 1.0 + 1.0) * hy
    ix1 = ((xf - dx) * sx - 1.0 + 1.0) * hx
    iy1 = ((yf - dy) * sy - 1.0 + 1.0) * hy
    fb = f_ptr + b * sfb
    ob = o_ptr + b * sob + y * soh + x * sow
    # corners and weights of both samples (zero padding: a corner outside the map has weight 0)
    xa0 = tl.floor(ix0)
    ya0 = tl.floor(iy0)
    xa1 = tl.floor(ix1)
    ya1 = tl.floor(iy1)
    fx0 = ix0 - xa0
    fy0 = iy0 - ya0
    fx1 = ix1 - xa1
    fy1 = iy1 - ya1
    xi0 = xa0.to(tl.int32)
    yi0 = ya0.to(tl.int32)
    xi1 = xa1.to(tl.int32)
    yi1 = ya1.to(tl.int32)
    vx00 = (xi0 >= 0) & (xi0 < W)
    vx01 = (xi0 + 1 >= 0) & (xi0 + 1 < W)
    vy00 = (yi0 >= 0) & (yi0 < H)
    vy01 = (yi0 + 1 >= 0) & (yi0 + 1 < H)
    vx10 = (xi1 >= 0) & (xi1 < W)
    vx11 = (xi1 + 1 >= 0) & (xi1 + 1 < W)
    vy10 = (yi1 >= 0) & (yi1 < H)
    vy11 = (yi1 + 1 >= 0) & (yi1 + 1 < H)
    m00 = valid & vx00 & vy00
    m01 = valid & vx01 & vy00
    m02 = valid & vx00 & vy01
    m03 = valid & vx01 & vy01
    m10 = valid & vx10 & vy10
    m11 = valid & vx11 & vy10
    m12 = valid & vx10 & vy11
    m13 = valid & vx11 & vy11
    w00 = (1.0 - fx0) * (1.0 - fy0) * mk
    w01 = fx0 * (1.0 - fy0) * mk
    w02 = (1.0 - fx0) * fy0 * mk
    w03 = fx0 * fy0 * mk
    mn = 1.0 - mk
    w10 = (1.0 - fx1) * (1.0 - fy1) * mn
    w11 = fx1 * (1.0 - fy1) * mn
    w12 = (1.0 - fx1) * fy1 * mn
    w13 = fx1 * fy1 * mn
    o00 = yi0 * sfh + xi0 * sfw
    o01 = o00 + sfw
    o02 = o00 + sfh
    o03 = o02 + sfw
    o10 = yi1 * sfh + xi1 * sfw
    o11 = o10 + sfw
    o12 = o10 + sfh
    o13 = o12 + sfw
    for c in range(C):
        fc = fb + c * sfc
        v = (tl.load(fc + o00, mask=m00, other=0.0).to(tl.float32) * w00
             + tl.load(fc + o01, mask=m01, other=0.0).to(tl.float32) * w01
             + tl.load(fc + o02, mask=m02, other=0.0).to(tl.float32) * w02
             + tl.load(fc + o03, mask=m03, other=0.0).to(tl.float32) * w03
             + tl.load(fc + o10, mask=m10, other=0.0).to(tl.float32) * w10
             + tl.load(fc + o11, mask=m11, other=0.0).to(tl.float32) * w11
             + tl.load(fc + o12, mask=m12, other=0.0).to(tl.float32) * w12
             + tl.load(fc + o13, mask=m13, other=0.0).to(tl.float32) * w13)
        tl.store(ob + c * soc, v.to(o_ptr.dtype.element_ty), mask=valid)


@torch.library.custom_op("dbis_miscfilter::warp_blend", mutates_args=())
def warp_blend(feat: torch.Tensor, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    B, Cc, H, W = feat.shape
    out = torch.empty_like(feat)               # same layout (channels-last or NCHW) as feat
    BLOCK = 128
    _warp_kernel[(triton.cdiv(H * W, BLOCK), B)](feat, flow, mask, out, Cc, H, W, *feat.stride(), *out.stride(),
                                                 *flow.stride(), mask.stride(0), mask.stride(2), mask.stride(3),
                                                 BLOCK=BLOCK, num_warps=4)
    return out


@warp_blend.register_fake
def _(feat, flow, mask):
    return torch.empty_like(feat)


@triton.jit
def _spec_kernel(v_ptr, w1_ptr, w2_ptr, o_ptr, N, scale, scale_out, C: tl.constexpr, BN: tl.constexpr, BH: tl.constexpr,
                 PREC: tl.constexpr):
    """One program: BN frequencies x all C channels of batch item b. h = relu(w1 @ [re; im] * scale) in chunks of BH
    hidden units, out = w2 @ h * scale_out accumulated in float32; real and imaginary parts interleaved in memory
    (float32, or float16 for the half-precision FFT of power-of-2 maps)."""
    pid, b = tl.program_id(0), tl.program_id(1)
    c = tl.arange(0, C)
    n = pid * BN + tl.arange(0, BN)
    off = b * C * N * 2 + c[None, :] * (N * 2) + n[:, None] * 2
    msk = (n < N)[:, None]
    re = (tl.load(v_ptr + off, mask=msk, other=0.0) * scale).to(w1_ptr.dtype.element_ty)
    im = (tl.load(v_ptr + off + 1, mask=msk, other=0.0) * scale).to(w1_ptr.dtype.element_ty)
    acc_r = tl.zeros([BN, C], tl.float32)
    acc_i = tl.zeros([BN, C], tl.float32)
    for j0 in range(0, 2 * C, BH):
        j = j0 + tl.arange(0, BH)
        w1r = tl.load(w1_ptr + j[None, :] * (2 * C) + c[:, None])            # [C, BH] = w1[j, :C]^T
        w1i = tl.load(w1_ptr + j[None, :] * (2 * C) + C + c[:, None])        # w1[j, C:]^T
        h = tl.dot(re, w1r, input_precision=PREC) + tl.dot(im, w1i, input_precision=PREC)
        h = tl.maximum(h, 0.0).to(w1_ptr.dtype.element_ty)                    # [BN, BH]
        w2r = tl.load(w2_ptr + c[None, :] * (2 * C) + j[:, None])            # [BH, C] = w2[:C, j]^T
        w2i = tl.load(w2_ptr + (C + c[None, :]) * (2 * C) + j[:, None])      # w2[C:, j]^T
        acc_r += tl.dot(h, w2r, input_precision=PREC)
        acc_i += tl.dot(h, w2i, input_precision=PREC)
    tl.store(o_ptr + off, (acc_r * scale_out).to(o_ptr.dtype.element_ty), mask=msk)
    tl.store(o_ptr + off + 1, (acc_i * scale_out).to(o_ptr.dtype.element_ty), mask=msk)


@triton.jit
def _herm_kernel(o_ptr, H, Wf, j, NBC, BLOCK: tl.constexpr):
    """Column j of a half spectrum [B*C, H, Wf, 2] made Hermitian along H in place: z[k] <- (z[k] + conj(z[-k])) / 2.
    One lane per pair (k, H - k), k = 0 .. H // 2, so each pair is read and written by the same lane."""
    pid, bc = tl.program_id(0), tl.program_id(1)
    kk = pid * BLOCK + tl.arange(0, BLOCK)
    m = kk <= H // 2
    k2 = (H - kk) % H
    base = o_ptr + bc * H * Wf * 2 + j * 2
    pa = base + kk * Wf * 2
    pb = base + k2 * Wf * 2
    ar = tl.load(pa, mask=m, other=0.0)
    ai = tl.load(pa + 1, mask=m, other=0.0)
    br = tl.load(pb, mask=m, other=0.0)
    bi = tl.load(pb + 1, mask=m, other=0.0)
    nr = (ar + br) * 0.5
    ni = (ai - bi) * 0.5
    tl.store(pa, nr, mask=m)
    tl.store(pa + 1, ni, mask=m)
    tl.store(pb, nr, mask=m)
    tl.store(pb + 1, -ni, mask=m)


@torch.library.custom_op("dbis_miscfilter::spec_mlp", mutates_args=())
def spec_mlp(v: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, scale: float, W: int,
             scale_out: float = -1.0) -> torch.Tensor:
    """v [B, C, H, W/2+1, 2] (the real view of rfft2(x), float32 or float16) -> scale_out * w2 @ relu(w1 @ (scale *
    [re; im])) per frequency (scale_out < 0: = scale), same layout and dtype, with columns 0 and W/2 (W even) then made
    Hermitian along H (see fast._herm_cols)."""
    v = v.contiguous()
    B, Cc, H, Wf, _ = v.shape
    N = H * Wf
    out = torch.empty_like(v)
    f32 = w1.dtype == torch.float32
    BN = (64 if Cc <= 32 else 32) // (2 if f32 else 1)
    _spec_kernel[(triton.cdiv(N, BN), B)](v, w1.contiguous(), w2.contiguous(), out, N, scale, scale if scale_out < 0 else scale_out, C=Cc, BN=BN, BH=32,
                                          PREC="ieee" if f32 else "tf32", num_warps=4, num_stages=1 if f32 else 2)
    for j in ([0, W // 2] if W % 2 == 0 else [0]):
        _herm_kernel[(triton.cdiv(H // 2 + 1, 128), B * Cc)](out, H, Wf, j, B * Cc, BLOCK=128, num_warps=4)
    return out


@spec_mlp.register_fake
def _(v, w1, w2, scale, W, scale_out=-1.0):
    return torch.empty_like(v)
