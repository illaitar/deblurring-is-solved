"""A 3x3 convolution (stride 1, zero padding 1) in Triton for float16 channels_last maps, with its bias, ReLU and
residual add in the same kernel (dbisf-DMPHN-1-2-4; the kernel of dbisf-MIMO-UNet, dbis/mimounet/blocks/triton_conv.py,
under its own op name). cuDNN leaves the bias, the ReLU and the residual add of every ResBlock to separate kernels that
read and write the whole map again; here a ResBlock is two kernels.

conv3x3(x, w, b, res=None, relu=False) -> y: x [N, C, H, W] float16 channels_last on the GPU, w the weight prepared by
weight() ([9 * C, Cout], float16), b float32 [Cout], res None or a map like y; y = conv(x) + b, then ReLU, then + res,
accumulated in float32 and rounded to float16 once. It is a torch custom op, so torch.compile keeps it as one opaque
kernel. Without triton (or on the CPU) callers use F.conv2d (fast.py checks AVAILABLE).
"""
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
    AVAILABLE = True
except ImportError:            # pragma: no cover
    AVAILABLE = False


def weight(w):
    """[Cout, Cin, 3, 3] -> [9 * Cin, Cout] float16, k = (ky * 3 + kx) * Cin + ci."""
    co, ci = w.shape[:2]
    return w.detach().permute(2, 3, 1, 0).reshape(9 * ci, co).to(torch.float16).contiguous()


if AVAILABLE:
    _CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                for m, nw, ns in ((256, 4, 3), (128, 4, 3), (128, 4, 4), (256, 8, 3), (64, 4, 3), (128, 8, 3))]

    # tuned once per channel count and epilogue (not per frame size); the tile size changes the speed only
    @triton.autotune(configs=_CONFIGS, key=["CIN", "COUT", "RELU", "RES"])
    @triton.jit
    def _conv3x3_kernel(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                        RELU: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                        BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ky in tl.static_range(3):
            ih = hq + (ky - 1)
            vy = mm & (ih >= 0) & (ih < H)
            for kx in tl.static_range(3):
                iw = wq + (kx - 1)
                v = vy & (iw >= 0) & (iw < W)
                src = offs_m + ((ky - 1) * W + (kx - 1))          # the neighbour in the same image when v
                for c0 in tl.static_range(0, CIN, BLOCK_K):
                    a = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
                    bw = tl.load(w_ptr + ((ky * 3 + kx) * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
                    acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])


if AVAILABLE:
    # 2-D pixel tiles (BLOCK_H x BLOCK_W): the 9 taps of a program read an (H+2) x (W+2) window, mostly from L1,
    # instead of three rows each read by three programs
    _TCONFIGS = [triton.Config({"BLOCK_H": bh, "BLOCK_W": bw}, num_warps=nw, num_stages=ns)
                 for bh, bw, nw, ns in ((8, 32, 4, 3), (16, 16, 4, 3), (4, 64, 4, 3), (16, 32, 8, 3), (8, 16, 4, 3),
                                        (4, 32, 4, 3), (8, 32, 8, 2), (2, 128, 4, 3))]

    @triton.autotune(configs=_TCONFIGS, key=["CIN", "COUT", "RELU", "RES"])
    @triton.jit
    def _conv3x3_tile_kernel(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                             RELU: tl.constexpr, RES: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
                             BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_t = tl.program_id(0)
        pid_n = tl.program_id(1)
        nb = tl.program_id(2)
        ntw = tl.cdiv(W, BLOCK_W)
        ty, tx = pid_t // ntw, pid_t % ntw
        loc = tl.arange(0, BLOCK_H * BLOCK_W)
        hq = ty * BLOCK_H + loc // BLOCK_W
        wq = tx * BLOCK_W + loc % BLOCK_W
        mm = (hq < H) & (wq < W)
        pix = (nb * H + hq) * W + wq
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_H * BLOCK_W, BLOCK_N), dtype=tl.float32)
        for ky in tl.static_range(3):
            ih = hq + (ky - 1)
            vy = mm & (ih >= 0) & (ih < H)
            for kx in tl.static_range(3):
                iw = wq + (kx - 1)
                v = vy & (iw >= 0) & (iw < W)
                src = pix + ((ky - 1) * W + (kx - 1))
                for c0 in tl.static_range(0, CIN, BLOCK_K):
                    a = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
                    bw = tl.load(w_ptr + ((ky * 3 + kx) * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
                    acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        out = pix[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])

TILED = True        # 2-D tiles from 64 input channels up (1280x720: 0.139 vs 0.145 ms at 64 channels), else 1-D
                    # (32 channels: 0.203 vs 0.223 ms)


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_dmphn::conv3x3", mutates_args=())
def conv3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor], relu: bool) -> torch.Tensor:
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * wd
    if res is not None:
        res = _cl(res.to(torch.float16))
    bn = min(cout, 128)
    if TILED and cin >= 64:
        grid = lambda meta: (triton.cdiv(h, meta["BLOCK_H"]) * triton.cdiv(wd, meta["BLOCK_W"]), cout // bn, n)  # noqa
        _conv3x3_tile_kernel[grid](x, w, b, res if res is not None else y, y, h, wd, CIN=cin, COUT=cout, RELU=relu,
                                   RES=res is not None, BLOCK_N=bn, BLOCK_K=min(cin, 64))
        return y
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), cout // bn)  # noqa: E731
    _conv3x3_kernel[grid](x, w, b, res if res is not None else y, y, m, h, wd, CIN=cin, COUT=cout, RELU=relu,
                          RES=res is not None, BLOCK_N=bn, BLOCK_K=min(cin, 64))
    return y


@conv3x3.register_fake
def _(x, w, b, res, relu):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


def usable(x, cout):
    """Whether conv3x3 can take x (else F.conv2d): float16 on the GPU, int32 offsets enough."""
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 31 and \
        x.shape[0] * x.shape[2] * x.shape[3] * cout < 2 ** 31
