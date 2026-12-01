"""Triton kernels of dbisf-BasicVSRPlusPlus (fast.py, dcn="triton"): the deformable im2col and the flow warp.

deform_cols(x, offset, mask, dg) -> cols (n, h*w, 9*c) in the dtype of x, columns ordered [tap][input channel], for a
3x3 kernel with stride 1, padding 1, dilation 1 (DCNv2: offset channels [group][tap][dy, dx], mask channels
[group][tap]). Every column value is mask * bilinear sample of x at (y + tap_y - 1 + dy, x + tap_x - 1 + dx), each of
the four neighbours zero outside the map, positions and weights in float32: torchvision's deformable_im2col_kernel.
A program takes a block of pixels and one (tap, group); x is read channels_last, so the channels of a group at one
neighbour are one vector. (Tried and slower on an A100: one program per tap writing whole row pieces, and the conv as
one implicit GEMM with the samples made in registers: 0.8 to 1.8 ms against 0.6 to 0.8 ms + 0.13 ms for the GEMM.) The matrix product with the weights,
permuted to the same column order (weight_cols), follows in fast.align.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _deform_cols_g(x_ptr, o_ptr, m_ptr, c_ptr, H, W, HW,
                   sxn, sxc, sxh, sxw, son, soc, soh, sow, smn, smc, smh, smw,
                   C: tl.constexpr, CG: tl.constexpr, BLOCK: tl.constexpr):
    """One program: a block of pixels, one (tap, group); the CG channels of the group as one vector."""
    pid = tl.program_id(0)
    tg = tl.program_id(1)
    b = tl.program_id(2)
    t = tg // (C // CG)
    g = tg % (C // CG)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pm = p < HW
    yo = p // W
    xo = p % W
    ob = o_ptr + b * son + yo * soh + xo * sow
    dy = tl.load(ob + (g * 18 + 2 * t) * soc, mask=pm, other=0.0).to(tl.float32)
    dx = tl.load(ob + (g * 18 + 2 * t + 1) * soc, mask=pm, other=0.0).to(tl.float32)
    mk = tl.load(m_ptr + b * smn + yo * smh + xo * smw + (g * 9 + t) * smc, mask=pm, other=0.0).to(tl.float32)
    py = yo.to(tl.float32) + (t // 3 - 1).to(tl.float32) + dy
    px = xo.to(tl.float32) + (t % 3 - 1).to(tl.float32) + dx
    y0f = tl.floor(py)
    x0f = tl.floor(px)
    ly = py - y0f
    lx = px - x0f
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    ch = tl.arange(0, CG)
    xb = x_ptr + b * sxn + (g * CG + ch)[None, :] * sxc
    acc = tl.zeros([BLOCK, CG], dtype=tl.float32)
    for k in tl.static_range(4):
        yy = y0 + (k // 2)
        xx = x0 + (k % 2)
        wy = ly if k // 2 == 1 else 1.0 - ly
        wx = lx if k % 2 == 1 else 1.0 - lx
        ok = pm & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        v = tl.load(xb + (yy * sxh + xx * sxw)[:, None], mask=ok[:, None], other=0.0).to(tl.float32)
        acc += v * (wy * wx * mk)[:, None]
    cp = c_ptr + (b * HW + p)[:, None] * (9 * C) + (t * C + g * CG + ch)[None, :]
    tl.store(cp, acc.to(c_ptr.dtype.element_ty), mask=pm[:, None])


def deform_cols(x, offset, mask, dg, block=128, warps=4):
    """Columns [tap][input channel] (see the module docstring); offset and mask in NCHW (pixel-contiguous) layout."""
    n, c, h, w = x.shape
    cols = torch.empty(n, h * w, c * 9, device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(h * w, block), 9 * dg, n)
    _deform_cols_g[grid](x, offset, mask, cols, h, w, h * w, *x.stride(), *offset.stride(), *mask.stride(),
                         C=c, CG=c // dg, BLOCK=block, num_warps=warps)
    return cols


def weight_cols(weight, dg=None):
    """Conv weight (o, c, 3, 3) -> (o, 9 * c) with the columns of deform_cols: [tap][input channel]."""
    o, c = weight.shape[:2]
    return weight.reshape(o, c, 9).permute(0, 2, 1).reshape(o, 9 * c).contiguous()


@triton.jit
def _warp(x_ptr, f_ptr, y_ptr, H, W, HW, sxn, sxc, sxh, sxw, sfn, sfc, sfh, sfw, syn, syc, syh, syw, sx, sy,
          C: tl.constexpr, ROUND16: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pm = p < HW
    yo = p // W
    xo = p % W
    fb = f_ptr + b * sfn + yo * sfh + xo * sfw
    fx = tl.load(fb, mask=pm, other=0.0).to(tl.float32)
    fy = tl.load(fb + sfc, mask=pm, other=0.0).to(tl.float32)
    gx = 2.0 * (xo.to(tl.float32) + fx) * sx - 1.0
    gy = 2.0 * (yo.to(tl.float32) + fy) * sy - 1.0
    if ROUND16:                                       # the authors' grid is a float16 tensor under autocast
        gx = gx.to(tl.float16).to(tl.float32)
        gy = gy.to(tl.float16).to(tl.float32)
    px = (gx + 1.0) * 0.5 * (W - 1)
    py = (gy + 1.0) * 0.5 * (H - 1)
    y0f = tl.floor(py)
    x0f = tl.floor(px)
    ly = py - y0f
    lx = px - x0f
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    ch = tl.arange(0, C)
    xb = x_ptr + b * sxn + ch[None, :] * sxc
    acc = tl.zeros([BLOCK, C], dtype=tl.float32)
    for k in tl.static_range(4):
        yy = y0 + (k // 2)
        xx = x0 + (k % 2)
        wy = ly if k // 2 == 1 else 1.0 - ly
        wx = lx if k % 2 == 1 else 1.0 - lx
        ok = pm & (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
        v = tl.load(xb + (yy * sxh + xx * sxw)[:, None], mask=ok[:, None], other=0.0).to(tl.float32)
        acc += v * (wy * wx)[:, None]
    yp = y_ptr + b * syn + (yo * syh + xo * syw)[:, None] + ch[None, :] * syc
    tl.store(yp, acc.to(y_ptr.dtype.element_ty), mask=pm[:, None])


def warp_cl(x, flow, block=64):
    """fast.warp (blocks/flow_warp.flow_warp, bilinear, zeros, align_corners=True) for channels_last x (n, c, h, w),
    c a power of two; flow (n, 2, h, w). Output channels_last, the dtype of x."""
    n, c, h, w = x.shape
    y = torch.empty_like(x, memory_format=torch.channels_last)
    grid = (triton.cdiv(h * w, block), n)
    _warp[grid](x, flow, y, h, w, h * w, *x.stride(), *flow.stride(), *y.stride(), 1.0 / max(w - 1, 1),
                1.0 / max(h - 1, 1), C=c, ROUND16=x.dtype == torch.float16, BLOCK=block)
    return y

