"""The trajectory-guided deformable 3x3 convolution of Motion-ETR (DCN_v2 ModulatedDeformConv with a mask of ones =
torchvision.ops.deform_conv2d, stride 1, padding 1) in Triton for float16 channels_last maps (dbisf-Motion-ETR).

One program takes a block of output pixels: for each of the 9 taps it reads the tap's offset (float32), samples the
input bilinearly at the 4 neighbours exactly as the DCNv2 / torchvision kernel does (zero outside the frame, a corner
outside the frame counts as zero), and multiplies the sampled [pixels, Cin] tile with the tap's [Cin, Cout] weight on
the tensor cores, accumulating in float32. The bias, the ReLU and the residual add of the decoder's deformable
residual blocks are in the epilogue, so a block is two kernels. torchvision runs an im2col of 9 x Cin float32 channels
per pixel to global memory and a GEMM (it autocasts the op to float32); here nothing but the output is written.

dcn3x3(x, off, w, b, res=None, relu=False) -> y: x [N, C, H, W] float16 channels_last; off [N, H, W, 18] float32
(channel 2k = dy, 2k + 1 = dx of tap k = ky * 3 + kx, torchvision's order, pixel-major); w prepared by weight()
([9 * Cin, Cout] float16); b float32 [Cout]; res None or a map like y. The sampled values are rounded to float16 for the
tensor-core product (torchvision: float32). A torch custom op, so torch.compile keeps it as one opaque kernel.
"""
from typing import Optional

import torch

from .triton_conv import AVAILABLE, _cl

if AVAILABLE:
    import triton
    import triton.language as tl


def weight(w):
    """[Cout, Cin, 3, 3] -> [9 * Cin, Cout] float16, row (ky * 3 + kx) * Cin + ci."""
    co, ci = w.shape[:2]
    return w.detach().permute(2, 3, 1, 0).reshape(9 * ci, co).to(torch.float16).contiguous()


if AVAILABLE:
    _CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                for m, nw, ns in ((64, 4, 2), (128, 4, 2), (128, 8, 2), (256, 8, 2), (64, 2, 2), (128, 4, 1),
                                  (256, 4, 1))]

    @triton.autotune(configs=_CONFIGS, key=["CIN", "COUT", "RELU", "RES"])
    @triton.jit
    def _dcn_kernel(x_ptr, o_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                    RELU: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = tl.arange(0, CIN)
        offs_n = tl.arange(0, COUT)
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        base = offs_m - hq * W - wq                       # first pixel of this image
        hf = hq.to(tl.float32)
        wf = wq.to(tl.float32)
        Hf = H * 1.0
        Wf = W * 1.0
        acc = tl.zeros((BLOCK_M, COUT), dtype=tl.float32)
        for k in tl.static_range(9):
            dy = tl.load(o_ptr + offs_m * 18 + 2 * k, mask=mm, other=0.0)
            dx = tl.load(o_ptr + offs_m * 18 + 2 * k + 1, mask=mm, other=0.0)
            py = hf + (k // 3 - 1) + dy
            px = wf + (k % 3 - 1) + dx
            inside = mm & (py > -1.0) & (py < Hf) & (px > -1.0) & (px < Wf)
            y0f = tl.floor(py)
            x0f = tl.floor(px)
            ly = py - y0f
            lx = px - x0f
            hy = 1.0 - ly
            hx = 1.0 - lx
            y0 = y0f.to(tl.int32)
            x0 = x0f.to(tl.int32)
            vy0 = inside & (y0 >= 0)
            vy1 = inside & (y0 + 1 <= H - 1)
            vx0 = x0 >= 0
            vx1 = x0 + 1 <= W - 1
            p00 = base + y0 * W + x0
            v00 = tl.load(x_ptr + p00[:, None] * CIN + offs_c[None, :], mask=(vy0 & vx0)[:, None], other=0.0)
            v01 = tl.load(x_ptr + (p00 + 1)[:, None] * CIN + offs_c[None, :], mask=(vy0 & vx1)[:, None], other=0.0)
            v10 = tl.load(x_ptr + (p00 + W)[:, None] * CIN + offs_c[None, :], mask=(vy1 & vx0)[:, None], other=0.0)
            v11 = tl.load(x_ptr + (p00 + W + 1)[:, None] * CIN + offs_c[None, :], mask=(vy1 & vx1)[:, None],
                          other=0.0)
            val = ((hy * hx)[:, None] * v00.to(tl.float32) + (hy * lx)[:, None] * v01.to(tl.float32)
                   + (ly * hx)[:, None] * v10.to(tl.float32) + (ly * lx)[:, None] * v11.to(tl.float32))
            wk = tl.load(w_ptr + (k * CIN + offs_c)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(val.to(tl.float16), wk, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])


if AVAILABLE:
    # 2-D pixel tiles: the trajectory samples of neighbouring rows overlap, so a BLOCK_H x BLOCK_W tile reuses more of
    # what it gathers from L1/L2 than a run of one row
    _TCONFIGS = [triton.Config({"BLOCK_H": bh, "BLOCK_W": bw}, num_warps=nw, num_stages=ns)
                 for bh, bw, nw, ns in ((8, 16, 4, 2), (8, 32, 4, 2), (16, 16, 4, 2), (4, 32, 4, 2), (16, 16, 8, 2),
                                        (8, 32, 8, 2), (4, 16, 2, 2), (16, 32, 8, 1))]

    @triton.autotune(configs=_TCONFIGS, key=["CIN", "COUT", "RELU", "RES"])
    @triton.jit
    def _dcn_tile_kernel(x_ptr, o_ptr, w_ptr, b_ptr, r_ptr, y_ptr, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                         RELU: tl.constexpr, RES: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
        pid_t = tl.program_id(0)
        nb = tl.program_id(1)
        ntw = tl.cdiv(W, BLOCK_W)
        ty, tx = pid_t // ntw, pid_t % ntw
        loc = tl.arange(0, BLOCK_H * BLOCK_W)
        hq = ty * BLOCK_H + loc // BLOCK_W
        wq = tx * BLOCK_W + loc % BLOCK_W
        mm = (hq < H) & (wq < W)
        base = nb * H * W
        pix = base + hq * W + wq
        offs_c = tl.arange(0, CIN)
        offs_n = tl.arange(0, COUT)
        hf = hq.to(tl.float32)
        wf = wq.to(tl.float32)
        Hf = H * 1.0
        Wf = W * 1.0
        acc = tl.zeros((BLOCK_H * BLOCK_W, COUT), dtype=tl.float32)
        for k in tl.static_range(9):
            dy = tl.load(o_ptr + pix * 18 + 2 * k, mask=mm, other=0.0)
            dx = tl.load(o_ptr + pix * 18 + 2 * k + 1, mask=mm, other=0.0)
            py = hf + (k // 3 - 1) + dy
            px = wf + (k % 3 - 1) + dx
            inside = mm & (py > -1.0) & (py < Hf) & (px > -1.0) & (px < Wf)
            y0f = tl.floor(py)
            x0f = tl.floor(px)
            ly = py - y0f
            lx = px - x0f
            hy = 1.0 - ly
            hx = 1.0 - lx
            y0 = y0f.to(tl.int32)
            x0 = x0f.to(tl.int32)
            vy0 = inside & (y0 >= 0)
            vy1 = inside & (y0 + 1 <= H - 1)
            vx0 = x0 >= 0
            vx1 = x0 + 1 <= W - 1
            p00 = base + y0 * W + x0
            v00 = tl.load(x_ptr + p00[:, None] * CIN + offs_c[None, :], mask=(vy0 & vx0)[:, None], other=0.0)
            v01 = tl.load(x_ptr + (p00 + 1)[:, None] * CIN + offs_c[None, :], mask=(vy0 & vx1)[:, None], other=0.0)
            v10 = tl.load(x_ptr + (p00 + W)[:, None] * CIN + offs_c[None, :], mask=(vy1 & vx0)[:, None], other=0.0)
            v11 = tl.load(x_ptr + (p00 + W + 1)[:, None] * CIN + offs_c[None, :], mask=(vy1 & vx1)[:, None],
                          other=0.0)
            val = ((hy * hx)[:, None] * v00.to(tl.float32) + (hy * lx)[:, None] * v01.to(tl.float32)
                   + (ly * hx)[:, None] * v10.to(tl.float32) + (ly * lx)[:, None] * v11.to(tl.float32))
            wk = tl.load(w_ptr + (k * CIN + offs_c)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(val.to(tl.float16), wk, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        out = pix[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])

TILED = False       # 1280x720, 32 -> 32 channels, real GoPro offsets (bench_dcn.py): runs of pixels 0.54 ms (ReLU) /
                    # 0.59 ms (residual), 2-D tiles 0.94 / 0.82 ms, torchvision float32 6.5 ms


@torch.library.custom_op("dbis_motionetr::dcn3x3", mutates_args=())
def dcn3x3(x: torch.Tensor, off: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor],
           relu: bool) -> torch.Tensor:
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    off = off.contiguous()
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    if res is not None:
        res = _cl(res.to(torch.float16))
    if TILED:
        grid = lambda meta: (triton.cdiv(h, meta["BLOCK_H"]) * triton.cdiv(wd, meta["BLOCK_W"]), n)  # noqa: E731
        _dcn_tile_kernel[grid](x, off, w, b, res if res is not None else y, y, h, wd, CIN=cin, COUT=cout, RELU=relu,
                               RES=res is not None)
        return y
    m = n * h * wd
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)  # noqa: E731
    _dcn_kernel[grid](x, off, w, b, res if res is not None else y, y, m, h, wd, CIN=cin, COUT=cout, RELU=relu,
                      RES=res is not None)
    return y


@dcn3x3.register_fake
def _(x, off, w, b, res, relu):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


def usable(x, cout):
    """Whether dcn3x3 can take x (else torchvision): float16 on the GPU, power-of-two channels >= 16, int32 offsets."""
    c = x.shape[1]
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and c >= 16 and c & (c - 1) == 0 and \
        cout >= 16 and cout & (cout - 1) == 0 and x.numel() < 2 ** 31 and x.shape[0] * x.shape[2] * x.shape[3] * 18 < 2 ** 31
