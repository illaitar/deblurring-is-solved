"""Triton kernel of dbisf-StarIR: the SpatialOperation of the StarModule, x * sigmoid(dwconv3x3(x) + b), in one pass
over a channels-last map:
    sgate(x, w, b)    x [B, H, W, C] float16 contiguous, w [C, 1, 3, 3], b [C] -> float16 [B, H, W, C]
Zero padding 1, float32 accumulation, one rounding to float16 at the end. (cuDNN's depthwise conv with a bias, then
the gate, reads and writes the map three times; the other depthwise convs of the block stay with cuDNN, which this
kernel does not beat, also not with the gated GELU of the DFFN fused in.)"""
import torch
import triton
import triton.language as tl

CONFIGS = [triton.Config({"BP": bp, "BC": bc}, num_warps=nw)
           for bp, bc, nw in [(16, 64, 2), (32, 64, 4), (64, 64, 4), (32, 32, 2), (64, 32, 4), (128, 32, 4), (64, 16, 2),
                              (128, 16, 4), (256, 16, 4), (16, 128, 4), (32, 128, 4), (64, 64, 8)]]


@triton.autotune(CONFIGS, key=["W", "C"])
@triton.jit
def _sgate_kernel(x_ptr, w_ptr, b_ptr, y_ptr, H, W, C, BP: tl.constexpr, BC: tl.constexpr):
    pw = tl.program_id(0)
    bh = tl.program_id(1)
    pc = tl.program_id(2)
    b = bh // H
    h = bh % H
    ws = pw * BP + tl.arange(0, BP)
    cs = pc * BC + tl.arange(0, BC)
    cm = cs < C
    acc = tl.zeros((BP, BC), dtype=tl.float32)
    ctr = tl.zeros((BP, BC), dtype=tl.float32)
    for di in tl.static_range(3):
        hh = h + di - 1
        hv = (hh >= 0) & (hh < H)
        for dj in tl.static_range(3):
            ww = ws + dj - 1
            m = (ww >= 0) & (ww < W) & hv
            base = ((b * H + hh) * W + ww).to(tl.int64) * C
            xv = tl.load(x_ptr + base[:, None] + cs[None, :], mask=m[:, None] & cm[None, :], other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + cs * 9 + (di * 3 + dj), mask=cm, other=0.0).to(tl.float32)
            acc += xv * wv[None, :]
            if di == 1:
                if dj == 1:
                    ctr = xv
    acc += tl.load(b_ptr + cs, mask=cm, other=0.0).to(tl.float32)[None, :]
    y = ctr * tl.sigmoid(acc)
    om = (ws < W)[:, None] & cm[None, :]
    ob = ((b * H + h) * W + ws).to(tl.int64) * C
    tl.store(y_ptr + ob[:, None] + cs[None, :], y.to(y_ptr.dtype.element_ty), mask=om)


def sgate(x, w, b):
    bb, h, wd, c = x.shape
    y = torch.empty_like(x)

    def grid(meta):
        return (triton.cdiv(wd, meta["BP"]), bb * h, triton.cdiv(c, meta["BC"]))
    _sgate_kernel[grid](x, w, b, y, h, wd, c)
    return y
