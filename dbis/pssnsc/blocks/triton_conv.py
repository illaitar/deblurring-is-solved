"""A 3x3 convolution (stride 1, zero padding 1) in Triton for float16 channels_last maps, with its bias, ReLU and
residual add in the same kernel (dbisf-PSS-NSC). cuDNN leaves the bias, the ReLU and the residual add of every ResBlock
to separate kernels that read and write the whole map again; with this kernel a ResBlock is two kernels instead of four.

An implicit GEMM: rows = output pixels (N * H * W, channels_last), columns = output channels, reduction over the
9 taps x Cin input channels. Unlike the kernel of dbisf-MIMO-UNet (dbis/mimounet/blocks/triton_conv.py, whose taps are
an unrolled static loop), the reduction is one runtime loop over BLOCK_K slices of the 9 * Cin axis, so Triton software-
pipelines the loads (num_stages) and the tile sizes BLOCK_M / BLOCK_N / BLOCK_K are all tuned (sweep_conv.py).

conv3x3(x, w, b, res=None, relu=False) -> y: x [N, C, H, W] float16 channels_last on the GPU, w the weight prepared by
weight() ([9 * C, Cout], float16), b float32 [Cout], res None or a map like y; y = conv(x) + b, then ReLU, then + res,
accumulated in float32 and rounded to float16 once. It is a torch custom op, so torch.compile keeps it as one opaque
kernel. Without triton callers use F.conv2d.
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


def _cfg(m, n, k, w, s, tw):
    return triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k, "TW": tw}, num_warps=w, num_stages=s)


if AVAILABLE:
    @triton.jit
    def _conv3x3_body(x_ptr, w_ptr, b_ptr, r_ptr, y_ptr, N, H, W, SIZE, CIN: tl.constexpr, COUT: tl.constexpr,
                      RELU: tl.constexpr, RES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr, TW: tl.constexpr):
        # a tile of BLOCK_M output pixels is BLOCK_M // TW rows x TW columns of one image, so the 9 taps of its
        # neighbours mostly hit the L1 / L2 lines its own rows already brought in
        TH: tl.constexpr = BLOCK_M // TW
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tw_n = tl.cdiv(W, TW)
        th_n = tl.cdiv(H, TH)
        img = pid_m // (tw_n * th_n)
        t = pid_m % (tw_n * th_n)
        loc = tl.arange(0, BLOCK_M)
        hq = (t // tw_n) * TH + loc // TW
        wq = (t % tw_n) * TW + loc % TW
        mm = (hq < H) & (wq < W) & (img < N)
        offs_m = (img * H + hq) * W + wq
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, 9 * CIN // BLOCK_K):
            tap = (kk * BLOCK_K) // CIN
            c0 = kk * BLOCK_K - tap * CIN
            dy = tap // 3 - 1
            dx = tap % 3 - 1
            ih = hq + dy
            iw = wq + dx
            v = mm & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            src = offs_m + (dy * W + dx)                      # the neighbour in the same image when v
            a = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
            bw = tl.load(w_ptr + (kk * BLOCK_K + offs_k)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(a, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        if RELU:
            acc = tl.maximum(acc, 0.0)
        out = offs_m[:, None] * COUT + offs_n[None, :]
        if RES:
            acc += tl.load(r_ptr + out, mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + out, acc.to(tl.float16), mask=mm[:, None])

    # configs: the best of a sweep at the PSS-NSC shapes (sweep_conv.py, logs/sweep2.log), per channel count; all
    # with BLOCK_K 32, so every config reduces over the 9 * Cin axis in the same slices and order
    CONFIGS = {
        32: [_cfg(256, 32, 32, 4, 3, 64), _cfg(256, 32, 32, 4, 3, 32), _cfg(256, 32, 32, 4, 3, 16),
             _cfg(128, 32, 32, 8, 4, 16)],
        64: [_cfg(128, 64, 32, 4, 3, 32), _cfg(128, 64, 32, 4, 4, 32), _cfg(256, 64, 32, 4, 3, 32),
             _cfg(128, 64, 32, 4, 4, 64)],
        128: [_cfg(128, 128, 32, 4, 4, 32), _cfg(128, 128, 32, 4, 3, 32), _cfg(128, 64, 32, 4, 3, 32),
              _cfg(128, 128, 32, 4, 4, 16)],
    }
    # tuned once per channel count, epilogue and size class (SIZE: N * H * W below 2^18, 2^20, 2^22, or larger), so a
    # test set with many frame sizes does not re-tune on every size
    _TUNED = {c: triton.autotune(configs=cf, key=["CIN", "COUT", "RELU", "RES", "SIZE"])(_conv3x3_body)
              for c, cf in CONFIGS.items()}


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


def launch(kernel, x, w, b, res, relu, **meta):
    """Run `kernel` (the autotuned one, or _conv3x3_body with an explicit config in meta)."""
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    y = torch.empty((n, cout, h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    if res is not None:
        res = _cl(res.to(torch.float16))
    grid = lambda mt: (n * triton.cdiv(h, mt["BLOCK_M"] // mt["TW"]) * triton.cdiv(wd, mt["TW"]),  # noqa: E731
                       cout // mt["BLOCK_N"])
    size = sum(n * h * wd >= 1 << e for e in (18, 20, 22))
    kernel[grid](x, w, b, res if res is not None else y, y, n, h, wd, size, CIN=cin, COUT=cout, RELU=relu,
                 RES=res is not None, **meta)
    return y


@torch.library.custom_op("dbis_pssnsc::conv3x3", mutates_args=())
def conv3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, res: Optional[torch.Tensor], relu: bool) -> torch.Tensor:
    return launch(_TUNED[max(32, w.shape[1])], x, w, b, res, relu)


@conv3x3.register_fake
def _(x, w, b, res, relu):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], h, wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)


def usable(x, cout):
    """Whether conv3x3 can take x (else F.conv2d): float16 on the GPU, 32 / 64 / 128 channels, int32 offsets enough."""
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.shape[1] == cout and cout in (32, 64, 128) and \
        x.numel() < 2 ** 31 and x.shape[0] * x.shape[2] * x.shape[3] * cout < 2 ** 31
