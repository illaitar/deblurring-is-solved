"""The depthwise 3x3 conv of a ChaIR ResBlock (proj, zero padding 1) with its bias and the GELU after it in one Triton
kernel, for float16 channels_last maps (dbisf-ChaIR).

dw3x3(x, w, b) -> GELU(dwconv(x) + b): x [N, C, H, W] float16 channels_last (the GELU'd output of conv1, realized),
w [9, C] float32 (tap ky * 3 + kx), b [C] float32; float32 accumulation, GELU of triton_gelu.py, one rounding to
float16. A torch custom op: torch.compile keeps it as one opaque kernel. Pixels x channel blocks per program
(bench_dw2.py: 32 channels 0.16 ms at 1280x720 against 0.31 for cuDNN's depthwise conv + GELU).
"""
import torch

try:
    import triton
    import triton.language as tl

    from .triton_gelu import gelu
    AVAILABLE = True
except ImportError:            # pragma: no cover
    AVAILABLE = False


def weight(w):
    """[C, 1, 3, 3] -> [9, C] float32."""
    return w.detach().reshape(w.shape[0], 9).t().float().contiguous()


if AVAILABLE:
    _CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_C": bc}, num_warps=nw)
                for m, bc, nw in ((64, 32, 2), (64, 32, 4), (128, 32, 4), (32, 64, 2), (32, 64, 4), (64, 64, 4),
                                  (16, 128, 2), (32, 128, 4), (32, 32, 2))]

    @triton.autotune(configs=_CONFIGS, key=["C"])
    @triton.jit
    def _dw_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, H, W, C: tl.constexpr, BLOCK_M: tl.constexpr,
                   BLOCK_C: tl.constexpr):
        pid = tl.program_id(0)
        pc = tl.program_id(1)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = pc * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = offs_c < C
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32) + tl.load(b_ptr + offs_c, mask=cm, other=0.0)[None, :]
        for ky in tl.static_range(3):
            ih = hq + (ky - 1)
            vy = mm & (ih >= 0) & (ih < H)
            for kx in tl.static_range(3):
                iw = wq + (kx - 1)
                v = vy & (iw >= 0) & (iw < W)
                src = offs_m + ((ky - 1) * W + (kx - 1))
                a = tl.load(x_ptr + src[:, None] * C + offs_c[None, :], mask=v[:, None] & cm[None, :], other=0.0)
                acc += a.to(tl.float32) * tl.load(w_ptr + (ky * 3 + kx) * C + offs_c, mask=cm, other=0.0)[None, :]
        acc = gelu(acc)
        tl.store(y_ptr + offs_m[:, None] * C + offs_c[None, :], acc.to(tl.float16), mask=mm[:, None] & cm[None, :])


def _cl(t):
    return t if t.is_contiguous(memory_format=torch.channels_last) else t.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_chair::dw3x3", mutates_args=())
def dw3x3(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    n, c, h, wd = x.shape
    x = _cl(x)
    y = torch.empty_like(x, memory_format=torch.channels_last)
    m = n * h * wd
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(c, meta["BLOCK_C"]))  # noqa: E731
    _dw_kernel[grid](x, w, b, y, m, h, wd, C=c)
    return y


@dw3x3.register_fake
def _(x, w, b):
    return torch.empty_like(x, memory_format=torch.channels_last)


def usable(x):
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 31
