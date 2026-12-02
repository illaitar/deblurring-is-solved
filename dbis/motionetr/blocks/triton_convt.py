"""The transposed convolution of DMPHN's decoders (kernel 4, stride 2, padding 1) in Triton for float16 channels_last
maps (dbisf-DMPHN-1-2-4, here for dbisf-Motion-ETR), split by output phase: output pixel (2i + a, 2j + b) takes the 2 x 2 input pixels
(i + a - 1 + t, j + b - 1 + s), t, s in {0, 1}, with kernel taps (3 - a - 2t, 3 - b - 2s). One program computes one
phase of a block of input positions and writes its outputs at their interleaved places, so there is no pixel shuffle
and no zero taps (cuDNN runs these as a dgrad kernel, 3x slower at 1280x720).

convt4x4(x, w, b) -> y: x [N, Cin, H, W] float16 channels_last, w prepared by weight() ([16 * Cin, Cout] float16), b
float32 [Cout]; y [N, Cout, 2H, 2W] float16 channels_last, accumulated in float32 and rounded once. A torch custom op.
"""
import torch

from .triton_conv import AVAILABLE, _cl

if AVAILABLE:
    import triton
    import triton.language as tl


def weight(wt):
    """ConvTranspose2d weight [Cin, Cout, 4, 4] -> [16 * Cin, Cout] float16, row (ky * 4 + kx) * Cin + ci."""
    ci, co = wt.shape[:2]
    return wt.detach().permute(2, 3, 0, 1).reshape(16 * ci, co).to(torch.float16).contiguous()


if AVAILABLE:
    _CONFIGS = [triton.Config({"BLOCK_M": m}, num_warps=nw, num_stages=ns)
                for m, nw, ns in ((128, 4, 3), (256, 4, 3), (64, 4, 3), (128, 8, 3), (256, 8, 3), (64, 2, 3))]

    @triton.autotune(configs=_CONFIGS, key=["CIN", "COUT"])
    @triton.jit
    def _convt_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, H, W, CIN: tl.constexpr, COUT: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        ph = tl.program_id(1)
        pid_n = tl.program_id(2)
        a = ph // 2
        b = ph % 2
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        nq = offs_m // (W * H)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for t in tl.static_range(2):
            dy = a - 1 + t
            ky = 3 - a - 2 * t
            ih = hq + dy
            vy = mm & (ih >= 0) & (ih < H)
            for s in tl.static_range(2):
                dx = b - 1 + s
                kx = 3 - b - 2 * s
                iw = wq + dx
                v = vy & (iw >= 0) & (iw < W)
                src = offs_m + (dy * W + dx)
                for c0 in tl.static_range(0, CIN, BLOCK_K):
                    xa = tl.load(x_ptr + src[:, None] * CIN + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
                    bw = tl.load(w_ptr + ((ky * 4 + kx) * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
                    acc = tl.dot(xa, bw, acc)
        acc += tl.load(b_ptr + offs_n)[None, :]
        opix = (nq * (2 * H) + 2 * hq + a) * (2 * W) + 2 * wq + b
        tl.store(y_ptr + opix[:, None] * COUT + offs_n[None, :], acc.to(tl.float16), mask=mm[:, None])


@torch.library.custom_op("dbis_motionetr::convt4x4", mutates_args=())
def convt4x4(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n, cin, h, wd = x.shape
    cout = w.shape[1]
    x = _cl(x)
    y = torch.empty((n, cout, 2 * h, 2 * wd), device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * wd
    bn = min(cout, 128)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), 4, cout // bn)  # noqa: E731
    _convt_kernel[grid](x, w, b, y, m, h, wd, CIN=cin, COUT=cout, BLOCK_N=bn, BLOCK_K=min(cin, 64))
    return y


@convt4x4.register_fake
def _(x, w, b):
    n, _, h, wd = x.shape
    return torch.empty((n, w.shape[1], 2 * h, 2 * wd), device=x.device, dtype=torch.float16,
                       memory_format=torch.channels_last)


def usable(x, cout):
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and 4 * x.shape[0] * x.shape[2] * x.shape[3] * \
        max(cout, x.shape[1]) < 2 ** 31
