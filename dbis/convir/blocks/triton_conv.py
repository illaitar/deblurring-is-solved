"""A 3x3 convolution (stride 1, zero padding 1) in Triton for float16 channels_last maps, with its bias, GELU (exact,
erf) and residual add in the same kernel (dbisf-ConvIR-L; the kernel of dbisf-MIMO-UNet, dbis/mimounet, with GELU in
place of ReLU). cuDNN leaves the bias, the GELU and the residual add of every ResBlock to separate kernels that read
and write the whole map again; at batch 1 and 32 channels that traffic costs about as much as the conv.

conv3x3(x, w, b, res=None, gelu=False) -> y: x [N, C, H, W] float16 channels_last on the GPU, w the weight prepared by
weight() ([9 * C, Cout], float16), b float32 [Cout], res None or a map like y; y = conv(x) + b, then GELU, then + res,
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

    # tuned once per channel count and epilogue, on the first frame size seen; the tile size changes the speed only
    @triton.autotune(configs=_CONFIGS, key=["CIN", "COUT", "GELU", "RES"])
    @triton.jit
    def _conv3x3_kernel(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                        GELU: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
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
        if GELU:
            acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])


    # 64+ channels: the 9 taps (x channel chunks) as one software-pipelined loop (async copies, num_stages deep),
    # faster than cuDNN + the fused epilogue there (sweep2.py); at 32 channels the unrolled kernel above wins
    _PCONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_K": k}, num_warps=nw, num_stages=ns)
                 for m, k, nw, ns in ((64, 64, 4, 2), (128, 32, 8, 3), (64, 32, 4, 2), (128, 32, 8, 4),
                                      (128, 64, 8, 4), (128, 64, 4, 3))]

    @triton.autotune(configs=_PCONFIGS, key=["CIN", "COUT", "GELU", "RES"])
    @triton.jit
    def _conv3x3_pipe(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                      GELU: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        NK: tl.constexpr = CIN // BLOCK_K
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for t in tl.range(0, 9 * NK):
            tap = t // NK
            c0 = (t % NK) * BLOCK_K
            dy = tap // 3 - 1
            dx = tap % 3 - 1
            ih = hq + dy
            iw = wq + dx
            v = mm & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            src = offs_m + (dy * W + dx)
            a = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
            bw = tl.load(w_ptr + (tap * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if GELU:
            acc = 0.5 * acc * (1.0 + tl.erf(acc * 0.7071067811865476))
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_convir::conv3x3", mutates_args=())
def conv3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor], gelu: bool) -> torch.Tensor:
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x.to(torch.float16))
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * wd
    if res is not None:
        res = _cl(res.to(torch.float16))
    bn = min(cout, 128)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), cout // bn)  # noqa: E731
    r = res if res is not None else y
    if cin >= 64:
        _conv3x3_pipe[grid](x, w, b, r, y, m, h, wd, CIN=cin, COUT=cout, GELU=gelu, RES=res is not None, BLOCK_N=bn)
    else:
        _conv3x3_kernel[grid](x, w, b, r, y, m, h, wd, CIN=cin, COUT=cout, GELU=gelu, RES=res is not None,
                              BLOCK_N=bn, BLOCK_K=min(cin, 64))
    return y


@conv3x3.register_fake
def _(x, w, b, res, gelu):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


def usable(x, cout):
    """Whether conv3x3 can take x (else F.conv2d): float16 on the GPU, int32 offsets enough."""
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 31 and \
        x.shape[0] * x.shape[2] * x.shape[3] * cout < 2 ** 31
