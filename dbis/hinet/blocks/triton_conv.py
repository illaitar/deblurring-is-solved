"""A multi-source convolution in Triton for float16 channels-last maps (dbisf-HINet): one kernel computes

    y = act( sum_{s < npre} conv_s(x_s) + b_pre ) + sum_{s >= npre} conv_s(x_s) + b_post (+ res)

where every conv_s is a 3x3 (stride 1, zero padding 1) or 1x1 convolution of its own source map x_s (up to four
sources), accumulated in float32 and rounded to float16 once. At full resolution (64 channels) cuDNN runs HINet's
3x3 convs at a third of the tensor-core peak and leaves the bias, LeakyReLU, the identity 1x1 conv, the cross-stage
fusion convs and the residual adds of every UNetConvBlock to further kernels that read and write the whole map again;
here a block is two kernels. The sources of a concat (the up blocks) are read in place (no concat), and a source may
be a channel slice of a channels-last map (its pixel stride is passed).

mconv(xs, ws, ks, npre, act, b_pre, b_post, res) -> y. xs: maps [N, C_s, H, W] float16 with channel stride 1 and
dense pixels (channels-last, or a channel slice of one); ws: weights from weight() ([k * k * C_s, Cout] float16);
ks: 3 or 1 per source; b_pre / b_post float32 [Cout] or None; res None or a map [N, Cout, H, W]. The tile config
changes only the speed: every output element is the same float32 sum in the same order.
"""
from typing import List, Optional

import torch

try:
    import triton
    import triton.language as tl
    AVAILABLE = True
except ImportError:            # pragma: no cover
    AVAILABLE = False

SLOPE = 0.2


def weight(w):
    """[Cout, Cin, k, k] -> [k * k * Cin, Cout] float16, row = (ky * k + kx) * Cin + ci."""
    co, ci, k = w.shape[:3]
    return w.detach().permute(2, 3, 1, 0).reshape(k * k * ci, co).to(torch.float16).contiguous()


if AVAILABLE:
    _CONFIGS = [triton.Config({"BLOCK_M": m, "BLOCK_N": n, "BLOCK_K": k}, num_warps=w, num_stages=s)
                for m, n, k, w, s in ((256, 64, 32, 4, 3), (128, 64, 32, 4, 3), (256, 128, 64, 8, 3),
                                      (128, 128, 64, 4, 3), (128, 64, 64, 4, 3), (256, 64, 64, 8, 3),
                                      (128, 128, 32, 4, 3), (256, 128, 32, 8, 3), (128, 64, 16, 4, 3),
                                      (128, 128, 16, 4, 3), (256, 64, 32, 4, 4),
                                      (128, 128, 32, 4, 4), (128, 128, 64, 8, 3), (64, 128, 64, 4, 3),
                                      (256, 64, 64, 4, 3))]

    def _prune(configs, named_args, **kw):
        named_args = {**named_args, **kw}
        cout = named_args["COUT"]
        cmin = min(c for c, k in ((named_args["C0"], named_args["K0"]), (named_args["C1"], named_args["K1"]),
                                  (named_args["C2"], named_args["K2"]), (named_args["C3"], named_args["K3"])) if k)
        out = [c for c in configs if c.kwargs["BLOCK_N"] <= cout and cout % c.kwargs["BLOCK_N"] == 0
               and c.kwargs["BLOCK_K"] <= cmin]
        return out or configs[:1]

    @triton.jit
    def _src(acc, x_ptr, w_ptr, S, offs_m, hq, wq, mm, H, W, offs_n, CIN: tl.constexpr, KS: tl.constexpr,
             COUT: tl.constexpr, BLOCK_K: tl.constexpr):
        offs_k = tl.arange(0, BLOCK_K)
        NK: tl.constexpr = CIN // BLOCK_K
        for t in range(KS * KS * NK):
            tap = t // NK
            c0 = (t % NK) * BLOCK_K
            if KS == 3:
                ky = tap // 3
                kx = tap % 3
                ih = hq + (ky - 1)
                iw = wq + (kx - 1)
                v = mm & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
                src = offs_m + ((ky - 1) * W + (kx - 1))
            else:
                v = mm
                src = offs_m
            a = tl.load(x_ptr + src[:, None] * S + (c0 + offs_k)[None, :], mask=v[:, None], other=0.0)
            b = tl.load(w_ptr + (tap * CIN + c0 + offs_k)[:, None] * COUT + offs_n[None, :])
            acc = tl.dot(a, b, acc)
        return acc

    @triton.autotune(configs=_CONFIGS, key=["C0", "C1", "C2", "C3", "K0", "K1", "K2", "K3", "COUT", "NPRE"],
                     prune_configs_by={"early_config_prune": _prune})
    @triton.jit
    def _mconv_kernel(x0, w0, s0, x1, w1, s1, x2, w2, s2, x3, w3, s3, bpre_ptr, bpost_ptr, r_ptr, rs, y_ptr, M, H, W,
                      C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr, C3: tl.constexpr,
                      K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr, K3: tl.constexpr,
                      NPRE: tl.constexpr, ACT: tl.constexpr, HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr,
                      RES: tl.constexpr, COUT: tl.constexpr, SLOPE_: tl.constexpr,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mm = offs_m < M
        wq = offs_m % W
        hq = (offs_m // W) % H
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc = _src(acc, x0, w0, s0, offs_m, hq, wq, mm, H, W, offs_n, C0, K0, COUT, BLOCK_K)
        if NPRE > 1:
            if K1 > 0:
                acc = _src(acc, x1, w1, s1, offs_m, hq, wq, mm, H, W, offs_n, C1, K1, COUT, BLOCK_K)
        if HAS_PRE:
            acc += tl.load(bpre_ptr + offs_n)[None, :]
        if ACT:
            acc = tl.where(acc >= 0, acc, acc * SLOPE_)
        if NPRE <= 1:
            if K1 > 0:
                acc = _src(acc, x1, w1, s1, offs_m, hq, wq, mm, H, W, offs_n, C1, K1, COUT, BLOCK_K)
        if K2 > 0:
            acc = _src(acc, x2, w2, s2, offs_m, hq, wq, mm, H, W, offs_n, C2, K2, COUT, BLOCK_K)
        if K3 > 0:
            acc = _src(acc, x3, w3, s3, offs_m, hq, wq, mm, H, W, offs_n, C3, K3, COUT, BLOCK_K)
        if HAS_POST:
            acc += tl.load(bpost_ptr + offs_n)[None, :]
        if RES:
            acc += tl.load(r_ptr + offs_m[:, None] * rs + offs_n[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        tl.store(y_ptr + offs_m[:, None] * COUT + offs_n[None, :], acc.to(tl.float16), mask=mm[:, None])


def _pix_stride(x):
    """The pixel stride of a channels-last map or channel slice of one (None if the layout does not qualify)."""
    n, c, h, w = x.shape
    s = x.stride()
    if s[1] != 1 or s[3] < c or s[2] != w * s[3] or (n > 1 and s[0] != h * s[2]):
        return None
    return s[3]


def _dense(x):
    return x if _pix_stride(x) is not None else x.contiguous(memory_format=torch.channels_last)


@torch.library.custom_op("dbis_hinet::mconv", mutates_args=())
def mconv(xs: List[torch.Tensor], ws: List[torch.Tensor], ks: List[int], npre: int, act: bool,
          b_pre: Optional[torch.Tensor], b_post: Optional[torch.Tensor], res: Optional[torch.Tensor]) -> torch.Tensor:
    xs = [_dense(x) for x in xs]
    n, _, h, wd = xs[0].shape
    cout = ws[0].shape[1]
    y = torch.empty((n, cout, h, wd), device=xs[0].device, dtype=torch.float16, memory_format=torch.channels_last)
    m = n * h * wd
    a = []
    for i in range(4):
        if i < len(xs):
            a += [xs[i], ws[i], _pix_stride(xs[i])]
        else:
            a += [xs[0], ws[0], 0]
    cs = [x.shape[1] for x in xs] + [0] * (4 - len(xs))
    kk = list(ks) + [0] * (4 - len(xs))
    if res is not None:
        res = _dense(res.to(torch.float16))
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), cout // meta["BLOCK_N"])  # noqa: E731
    _mconv_kernel[grid](*a, b_pre if b_pre is not None else y, b_post if b_post is not None else y,
                        res if res is not None else y, _pix_stride(res) if res is not None else 0, y, m, h, wd,
                        C0=cs[0], C1=cs[1], C2=cs[2], C3=cs[3], K0=kk[0], K1=kk[1], K2=kk[2], K3=kk[3],
                        NPRE=npre, ACT=act, HAS_PRE=b_pre is not None, HAS_POST=b_post is not None,
                        RES=res is not None, COUT=cout, SLOPE_=SLOPE)
    return y


@mconv.register_fake
def _(xs, ws, ks, npre, act, b_pre, b_post, res):
    n, _, h, wd = xs[0].shape
    return torch.empty((n, ws[0].shape[1], h, wd), device=xs[0].device, dtype=torch.float16,
                       memory_format=torch.channels_last)


def reference(xs, ws, ks, npre, act, b_pre, b_post, res):
    """The same sum with torch ops (float32): for tests and for maps the kernel cannot take."""
    acc = 0
    for i, (x, w, k) in enumerate(zip(xs, ws, ks)):
        ci = x.shape[1]
        w4 = w.float().reshape(k, k, ci, -1).permute(3, 2, 0, 1)
        acc = acc + torch.nn.functional.conv2d(x.float(), w4, None, 1, k // 2)
        if i == npre - 1:
            if b_pre is not None:
                acc = acc + b_pre.view(1, -1, 1, 1)
            if act:
                acc = torch.nn.functional.leaky_relu(acc, SLOPE)
    if b_post is not None:
        acc = acc + b_post.view(1, -1, 1, 1)
    if res is not None:
        acc = acc + res.float()
    return acc.to(torch.float16).contiguous(memory_format=torch.channels_last)


def usable(x):
    return AVAILABLE and x.is_cuda and x.dtype == torch.float16 and x.numel() < 2 ** 31
