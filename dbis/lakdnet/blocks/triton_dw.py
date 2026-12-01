"""Depthwise convs of dbisf-LaKDNet as Triton kernels on channels-last maps [B, H, W, C], with their epilogues fused:

  dw_gelu_add(x, w, r)   gelu(dwconv_k(x)) + r          the mixer's two depthwise 7x7 steps (r: its residual)
  dw_gate(h, w)          gelu(dwconv_3(h[..., :c])) * dwconv_3(h[..., c:])     the FFN's depthwise 3x3 + gate

w is [k, k, C] (C of the input) in float32, zero padding k // 2, float32 accumulation, exact GELU (erf). A program
computes 4 output rows x BW columns x BC channels: every input tile is loaded and converted to float32 once and added
into each of the (up to k) output rows it feeds, so a 7x7 conv converts 2.5 input values per output instead of 49 (the
float16 -> float32 conversions, not the memory traffic, bound the simple one-row kernel and cudnn alike).
Registered as torch custom ops (lakdnet::dw_gelu_add, lakdnet::dw_gate), so torch.compile keeps each as one kernel and
its graph stays small (a sum of 49 shifted maps per 7x7 conv makes compilation take tens of minutes)."""
import torch
import triton
import triton.language as tl

BH = 4          # output rows per program (the kernels hold BH accumulators)
_CFG = [triton.Config({"BW": bw}, num_warps=nw) for bw, nw in ((32, 2), (32, 4), (64, 4), (64, 8), (128, 4), (128, 8))]


@triton.jit
def _gelu(a):
    return 0.5 * a * (1.0 + tl.math.erf(a * 0.7071067811865476))


@triton.jit
def _tap(acc, x, Wt, dy: tl.constexpr, dx: tl.constexpr, K: tl.constexpr, CX, coff, cs, cm):
    w = tl.load(Wt + (dy * K + dx) * CX + coff + cs, mask=cm, other=0.0)
    return acc + x * w[None, :]


@triton.jit
def _dw_kernel(X, Wt, R, Y, H, W, C, K: tl.constexpr, BC: tl.constexpr, BW: tl.constexpr, EVEN_C: tl.constexpr,
               GATE: tl.constexpr):
    pid = tl.program_id(0)
    pw = tl.program_id(1)
    pc = tl.program_id(2)
    nhb = tl.cdiv(H, 4)
    b = pid // nhb
    h0 = (pid % nhb) * 4
    ws = pw * BW + tl.arange(0, BW)
    cs = pc * BC + tl.arange(0, BC)
    cm = cs < C
    P: tl.constexpr = K // 2
    CX = 2 * C if GATE else C
    base = X + b * H * W * CX
    off0 = ws[:, None] * CX + cs[None, :]
    a0 = tl.zeros((BW, BC), dtype=tl.float32)
    a1 = tl.zeros((BW, BC), dtype=tl.float32)
    a2 = tl.zeros((BW, BC), dtype=tl.float32)
    a3 = tl.zeros((BW, BC), dtype=tl.float32)
    g0 = tl.zeros((BW, BC), dtype=tl.float32)
    g1 = tl.zeros((BW, BC), dtype=tl.float32)
    g2 = tl.zeros((BW, BC), dtype=tl.float32)
    g3 = tl.zeros((BW, BC), dtype=tl.float32)
    for i in tl.static_range(K + 3):                     # input row h0 - P + i feeds output rows r = i - dy
        hi = h0 - P + i
        hok = (hi >= 0) & (hi < H)
        for dx in tl.static_range(K):
            wc = ws + dx - P
            m = ((wc >= 0) & (wc < W))[:, None] & hok
            if not EVEN_C:
                m = m & cm[None, :]
            o = off0 + (hi * W + dx - P) * CX
            x = tl.load(base + o, mask=m, other=0.0).to(tl.float32)
            if GATE:
                x2 = tl.load(base + o + C, mask=m, other=0.0).to(tl.float32)
            if i < K:
                a0 = _tap(a0, x, Wt, i, dx, K, CX, 0, cs, cm)
                if GATE:
                    g0 = _tap(g0, x2, Wt, i, dx, K, CX, C, cs, cm)
            if i >= 1:
                if i - 1 < K:
                    a1 = _tap(a1, x, Wt, i - 1, dx, K, CX, 0, cs, cm)
                    if GATE:
                        g1 = _tap(g1, x2, Wt, i - 1, dx, K, CX, C, cs, cm)
            if i >= 2:
                if i - 2 < K:
                    a2 = _tap(a2, x, Wt, i - 2, dx, K, CX, 0, cs, cm)
                    if GATE:
                        g2 = _tap(g2, x2, Wt, i - 2, dx, K, CX, C, cs, cm)
            if i >= 3:
                a3 = _tap(a3, x, Wt, i - 3, dx, K, CX, 0, cs, cm)
                if GATE:
                    g3 = _tap(g3, x2, Wt, i - 3, dx, K, CX, C, cs, cm)
    wm = (ws < W)[:, None]
    if not EVEN_C:
        wm = wm & cm[None, :]
    for r in tl.static_range(4):
        if r == 0:
            a, g = a0, g0
        elif r == 1:
            a, g = a1, g1
        elif r == 2:
            a, g = a2, g2
        else:
            a, g = a3, g3
        hr = h0 + r
        off = ((b * H + hr) * W + ws)[:, None] * C + cs[None, :]
        om = wm & (hr < H)
        if GATE:
            y = _gelu(a) * g
        else:
            y = _gelu(a) + tl.load(R + off, mask=om, other=0.0).to(tl.float32)
        tl.store(Y + off, y.to(Y.dtype.element_ty), mask=om)


_dw_tuned = triton.autotune(configs=_CFG, key=["H", "W", "C", "K", "GATE"])(_dw_kernel)


def _bc(c):
    return 16          # 16 channels per program: wider blocks spill the four accumulators (10x slower at 32)


def _launch(x, w, r, gate):
    b, h, wd, cx = x.shape
    c = cx // 2 if gate else cx
    assert x.numel() < 2 ** 31 and w.dtype == torch.float32
    y = x.new_empty(b, h, wd, c)
    bc = _bc(c)
    grid = lambda meta: (b * triton.cdiv(h, BH), triton.cdiv(wd, meta["BW"]), triton.cdiv(c, bc))  # noqa: E731
    _dw_tuned[grid](x, w, y if r is None else r, y, h, wd, c, K=w.shape[0], BC=bc, EVEN_C=c % bc == 0, GATE=gate)
    return y


@torch.library.custom_op("lakdnet::dw_gelu_add", mutates_args=())
def dw_gelu_add(x: torch.Tensor, w: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    return _launch(x.contiguous(), w.float().contiguous(), r.contiguous(), False)


@dw_gelu_add.register_fake
def _(x, w, r):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("lakdnet::dw_gate", mutates_args=())
def dw_gate(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return _launch(x.contiguous(), w.float().contiguous(), None, True)


@dw_gate.register_fake
def _(x, w):
    return x.new_empty(*x.shape[:-1], x.shape[-1] // 2)
