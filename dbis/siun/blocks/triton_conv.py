"""A 3x3 convolution (stride 1, zero padding 1) in Triton for float16 channels-last maps with its bias, ReLU and residual
add in the same kernel (dbisf-SIUN; the kernel of dbis/mimounet/blocks/triton_conv.py, extended to read a channel prefix
of a wider map and to write into a channel slice of one, for the residual dense blocks).

conv3x3(x, w, b, res, relu, cin) -> y: x [N, C, H, W] float16 channels-last (its first `cin` channels are read), w the
weight prepared by weight() ([9 * cin, Cout] float16), b float32 [Cout], res None or a map like y; y = conv(x) + b,
then ReLU, then + res, accumulated in float32 and rounded to float16 once.
conv3x3_into(buf, w, b, cin, off): the same with ReLU, reading channels [0, cin) of buf and writing channels
[off, off + Cout) of buf in place (buf [N, Ctot, H, W] float16 channels-last). Both are torch custom ops, so
torch.compile keeps each as one opaque kernel. Without triton (or off the GPU) fast.py uses F.conv2d (usable()).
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
    # TW = 0: BLOCK_M consecutive pixels of the flattened map (the mimounet kernel); TW > 0: a 2D tile of
    # BLOCK_M / TW rows x TW columns, so the row above and below of the 3x3 window are mostly read again from L1
    _CONFIGS = [triton.Config({"BLOCK_M": m, "TW": tw}, num_warps=nw, num_stages=ns)
                for m, tw, nw, ns in ((256, 0, 4, 2), (128, 0, 4, 3), (256, 32, 4, 2), (256, 64, 4, 2),
                                      (128, 32, 4, 3), (128, 16, 4, 3), (256, 32, 8, 3), (512, 64, 8, 2))]

    # tuned once per channel layout, epilogue and map size class (MKEY = bit length of the pixel count: the four
    # pyramid levels differ 4x in size); the tile changes the speed only, not the result
    @triton.autotune(configs=_CONFIGS, key=["CIN", "XS", "COUT", "YS", "RELU", "RES", "MKEY"])
    @triton.jit
    def _conv3x3_kernel(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, MKEY, CIN: tl.constexpr, XS: tl.constexpr,
                        COUT: tl.constexpr, YS: tl.constexpr, YO: tl.constexpr, RELU: tl.constexpr,
                        RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                        TW: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        if TW == 0:
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            mm = offs_m < M
            wq = offs_m % W
            hq = (offs_m // W) % H
        else:                                  # batch 1 only (_launch)
            ntx = tl.cdiv(W, TW)
            p = tl.arange(0, BLOCK_M)
            hq = (pid_m // ntx) * (BLOCK_M // TW) + p // TW
            wq = (pid_m % ntx) * TW + p % TW
            mm = (hq < H) & (wq < W)
            offs_m = hq * W + wq
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ky in tl.static_range(3):
            ih = hq + (ky - 1)
            vy = mm & (ih >= 0) & (ih < H)
            for kx in tl.static_range(3):
                iw = wq + (kx - 1)
                v = vy & (iw >= 0) & (iw < W)
                src = offs_m + ((ky - 1) * W + (kx - 1))          # the neighbour in the same image when v
                for c0 in tl.static_range(0, CIN, BLOCK_K):
                    a = tl.load(x_ptr + src[:, None] * XS + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
                    bw = tl.load(w_ptr + ((ky * 3 + kx) * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
                    acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        if RES:
            acc += tl.load(r_ptr + offs_m[:, None] * COUT + offs_n[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_m[:, None] * YS + YO + offs_n[None, :], acc.to(tl.float16), mask=mm[:, None])


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


def _launch(x, w, b, res, relu, cin, y, ys, yo):
    n, xs, h, wd = x.shape
    cout = w.shape[1]
    m = n * h * wd
    bn = min(cout, 128)
    def grid(meta):
        if meta["TW"] == 0:
            return triton.cdiv(m, meta["BLOCK_M"]), cout // bn
        return triton.cdiv(h, meta["BLOCK_M"] // meta["TW"]) * triton.cdiv(wd, meta["TW"]), cout // bn
    assert n == 1 or all(c.kwargs["TW"] == 0 for c in _conv3x3_kernel.configs)
    _conv3x3_kernel[grid](x, w, b, res if res is not None else y, y, m, h, wd, m.bit_length(), CIN=cin, XS=xs, COUT=cout, YS=ys,
                          YO=yo, RELU=relu, RES=res is not None, BLOCK_N=bn, BLOCK_K=64 if cin % 64 == 0 else 32)


@torch.library.custom_op("dbis_siun::conv3x3", mutates_args=())
def conv3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor], relu: bool,
            cin: int) -> torch.Tensor:
    n, _, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    if res is not None:
        res = _cl(res.to(torch.float16))
    _launch(x, w, b, res, relu, cin, y, cout, 0)
    return y


@conv3x3.register_fake
def _(x, w, b, res, relu, cin):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


@torch.library.custom_op("dbis_siun::conv3x3_into", mutates_args=("buf",))
def conv3x3_into(buf: torch.Tensor, w: torch.Tensor, b: torch.Tensor, cin: int, off: int) -> None:
    _launch(buf, w, b, None, True, cin, buf, buf.shape[1], off)


@conv3x3_into.register_fake
def _(buf, w, b, cin, off):
    return None


def usable(x):
    """Whether the kernels can take x (else F.conv2d): float16 on the GPU, int32 offsets enough."""
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 30
