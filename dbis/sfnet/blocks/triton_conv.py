"""A 3x3 convolution (stride 1, zero padding 1) in Triton for float16 channels_last maps, with its bias, activation
(GELU of triton_gelu.py, or ReLU) and residual add in the same kernel (dbisf-SFNet, copied from dbisf-ChaIR; the kernel of dbisf-MIMO-UNet with a GELU epilogue).
cuDNN leaves the bias-free epilogue of every ResBlock conv (GELU after conv1, the residual add after conv2) to separate
kernels that read and write the whole map again; at 32 channels and full resolution that traffic dominates.

conv3x3(x, w, b, res=None, act=0) -> y: x [N, C, H, W] float16 channels_last on the GPU, w the weight prepared by
weight() ([9 * C, Cout], float16), b float32 [Cout], res None or a map like y, act 0 none, 1 ReLU, 2 GELU (erf);
y = act(conv(x) + b) + res, accumulated in float32 and rounded to float16 once. It is a torch custom op, so
torch.compile keeps it as one opaque kernel. Without triton (or on the CPU) callers use F.conv2d (fast.py checks
usable()).
"""
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    from .triton_gelu import gelu
    AVAILABLE = True
except ImportError:            # pragma: no cover
    AVAILABLE = False


def weight(w):
    """[Cout, Cin, 3, 3] -> [9 * Cin, Cout] float16, k = (ky * 3 + kx) * Cin + ci."""
    co, ci = w.shape[:2]
    return w.detach().permute(2, 3, 1, 0).reshape(9 * ci, co).to(torch.float16).contiguous()


if AVAILABLE:
    # a sweep at 1280x720 (bench_conv.py): 32 channels BLOCK_M 256 / 4 warps / 3 stages, 64 channels 128-256
    _CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                for m in (64, 128, 256, 512) for nw in (4, 8) for ns in (2, 3, 4)]

    # tuned once per channel count and epilogue, on the first frame size seen; the tile size changes the speed only.
    # The taps and channel chunks are one dynamic loop, so triton pipelines their loads (num_stages).
    @triton.autotune(configs=_CONFIGS, key=["CIN", "COUT", "ACT", "RES"])
    @triton.jit
    def _conv3x3_kernel(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                        ACT: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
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
        NK: tl.constexpr = CIN // BLOCK_K
        for it in range(9 * NK):
            tap = it // NK
            c0 = (it % NK) * BLOCK_K
            ky = tap // 3
            kx = tap % 3
            ih = hq + (ky - 1)
            iw = wq + (kx - 1)
            v = mm & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            src = offs_m + ((ky - 1) * W + (kx - 1))          # the neighbour in the same image when v
            a = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
            bw = tl.load(w_ptr + (tap * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if ACT == 1:
            acc = tl.maximum(acc, 0.0)
        if ACT == 2:
            acc = gelu(acc)
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_sfnet::conv3x3", mutates_args=())
def conv3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor], act: int) -> torch.Tensor:
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * wd
    if res is not None:
        res = _cl(res.to(torch.float16))
    bn = min(cout, 128)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), cout // bn)  # noqa: E731
    _conv3x3_kernel[grid](x, w, b, res if res is not None else y, y, m, h, wd, CIN=cin, COUT=cout, ACT=act,
                          RES=res is not None, BLOCK_N=bn, BLOCK_K=min(cin, 32))
    return y


@conv3x3.register_fake
def _(x, w, b, res, act):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


def usable(x, cout):
    """Whether conv3x3 can take x (else F.conv2d): float16 on the GPU, int32 offsets enough."""
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 31 and \
        x.shape[0] * x.shape[2] * x.shape[3] * cout < 2 ** 31
