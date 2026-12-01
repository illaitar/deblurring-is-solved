"""dbisf-UFPNet: the whole kernel estimation after the code convs in one Triton kernel (a torch custom op): per pixel,
the softmax of the code logits, the code normalisation, the Gaussian noise scaled by the uncertainty (mean sigmoid of
the var logits), the five inverse couplings and batch norms of the flow prior, and the sigmoid post-processing. The
pixel's 361 values stay in registers (two halves, [even, odd] kernel indices, padded to 256 each); the flow's small
products run on tensor cores (float16 inputs, float32 accumulation, float32 state). Reads the two logit maps once,
writes the kernel map once. Noise: tl.randn from a seed drawn with torch's generator on the device (so
torch.manual_seed makes it repeatable and CUDA graphs draw new noise on every replay)."""
import torch
import triton
import triton.language as tl

P = 256        # one half of the kernel vector, padded
H = 64         # hidden width of the couplings (s: 25, t: 25), padded


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _flow_kernel(L, LB, VL, VB, OUT, SEED, W1, B1, W2, B2, W3S, B3S, W3T, B3T, BAE, BBE, BAO, BBO, N,
                 LD: tl.constexpr, KD: tl.constexpr, NE: tl.constexpr, NO: tl.constexpr, NV: tl.constexpr, HD: tl.constexpr,
                 PAR: tl.constexpr, NST: tl.constexpr, NOISE: tl.constexpr, S16: tl.constexpr, ALPHA: tl.constexpr, NORM: tl.constexpr,
                 BM: tl.constexpr, P: tl.constexpr, H: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < N
    c = tl.arange(0, P)
    hc = tl.arange(0, H)
    me = c < NE
    mo = c < NO
    base = rows[:, None].to(tl.int64) * LD
    # softmax of the code logits
    le = tl.load(L + base + c[None, :], mask=rm[:, None] & me[None, :], other=0.0).to(tl.float32)
    lo = tl.load(L + base + NE + c[None, :], mask=rm[:, None] & mo[None, :], other=0.0).to(tl.float32)
    le = tl.where(me[None, :], le + tl.load(LB + c, mask=me, other=0.0)[None, :], float("-inf"))
    lo = tl.where(mo[None, :], lo + tl.load(LB + NE + c, mask=mo, other=0.0)[None, :], float("-inf"))
    m = tl.maximum(tl.max(le, 1), tl.max(lo, 1))
    ee = tl.exp(le - m[:, None])
    eo = tl.exp(lo - m[:, None])
    s = tl.sum(ee, 1) + tl.sum(eo, 1)
    pe = ee / s[:, None]
    po = eo / s[:, None]
    mu = (tl.sum(pe, 1) + tl.sum(po, 1)) / NV
    de = tl.where(me[None, :], pe - mu[:, None], 0.0)
    do = tl.where(mo[None, :], po - mu[:, None], 0.0)
    sd = tl.sqrt((tl.sum(de * de, 1) + tl.sum(do * do, 1)) / (NV - 1))
    # uncertainty: mean sigmoid of the var logits
    ve = tl.load(VL + base + c[None, :], mask=rm[:, None] & me[None, :], other=0.0).to(tl.float32)
    vo = tl.load(VL + base + NE + c[None, :], mask=rm[:, None] & mo[None, :], other=0.0).to(tl.float32)
    ve = tl.where(me[None, :], tl.sigmoid(ve + tl.load(VB + c, mask=me, other=0.0)[None, :]), 0.0)
    vo = tl.where(mo[None, :], tl.sigmoid(vo + tl.load(VB + NE + c, mask=mo, other=0.0)[None, :]), 0.0)
    v = (tl.sum(ve, 1) + tl.sum(vo, 1)) / NV
    if NOISE:
        seed = tl.load(SEED)
        c2 = tl.arange(0, P // 2)
        off = rows[:, None] * P + c2[None, :]
        n1, n2, n3, n4 = tl.randn4x(seed, off)         # 4 normals per Philox call; their order is immaterial (iid)
        ze = tl.reshape(tl.join(n1, n2), [BM, P])
        zo = tl.reshape(tl.join(n3, n4), [BM, P])
    else:
        ze = tl.zeros([BM, P], dtype=tl.float32)
        zo = tl.zeros([BM, P], dtype=tl.float32)
    sc = tl.sqrt(1.0 - v * v)
    ue = tl.where(me[None, :], de / sd[:, None] * sc[:, None] + ze * v[:, None], 0.0)
    uo = tl.where(mo[None, :], do / sd[:, None] * sc[:, None] + zo * v[:, None], 0.0)
    # the flow: batch norm, then coupling, NST times (state float32, or float16 with S16)
    if S16:
        ue = ue.to(tl.float16)
        uo = uo.to(tl.float16)
    for st in tl.static_range(NST):
        ue = ue.to(tl.float32) * tl.load(BAE + st * P + c)[None, :] + tl.load(BBE + st * P + c)[None, :]
        uo = uo.to(tl.float32) * tl.load(BAO + st * P + c)[None, :] + tl.load(BBO + st * P + c)[None, :]
        if S16:
            ue = ue.to(tl.float16)
            uo = uo.to(tl.float16)
        if ((PAR >> st) & 1) == 1:
            kept = uo
        else:
            kept = ue
        w1 = tl.load(W1 + st * P * H + c[:, None] * H + hc[None, :])
        h = tl.dot(kept.to(tl.float16), w1) + tl.load(B1 + st * H + hc)[None, :]
        h = tl.where(hc[None, :] < HD, _tanh(h), tl.maximum(h, 0.0))
        w2 = tl.load(W2 + st * H * H + hc[:, None] * H + hc[None, :])
        h = tl.dot(h.to(tl.float16), w2) + tl.load(B2 + st * H + hc)[None, :]
        h = tl.where(hc[None, :] < HD, _tanh(h), tl.maximum(h, 0.0)).to(tl.float16)
        ss = tl.dot(h, tl.load(W3S + st * H * P + hc[:, None] * P + c[None, :])) + tl.load(B3S + st * P + c)[None, :]
        tt = tl.dot(h, tl.load(W3T + st * H * P + hc[:, None] * P + c[None, :])) + tl.load(B3T + st * P + c)[None, :]
        if ((PAR >> st) & 1) == 1:
            ue = (ue.to(tl.float32) * tl.exp(ss) + tt).to(ue.dtype)
        else:
            uo = (uo.to(tl.float32) * tl.exp(ss) + tt).to(uo.dtype)
    ue = ue.to(tl.float32)
    uo = uo.to(tl.float32)
    ke = (tl.sigmoid(ue) - ALPHA) / (1.0 - 2.0 * ALPHA) * NORM
    ko = (tl.sigmoid(uo) - ALPHA) / (1.0 - 2.0 * ALPHA) * NORM
    ob = rows[:, None].to(tl.int64) * KD
    tl.store(OUT + ob + c[None, :], ke.to(OUT.dtype.element_ty), mask=rm[:, None] & me[None, :])
    tl.store(OUT + ob + NE + c[None, :], ko.to(OUT.dtype.element_ty), mask=rm[:, None] & mo[None, :])
    zc = tl.arange(0, 16)
    zero = tl.zeros([BM, 16], dtype=OUT.dtype.element_ty)
    tl.store(OUT + ob + NV + zc[None, :], zero, mask=rm[:, None] & (zc[None, :] < KD - NV))


def pack_flow(flow, ne, no, dev):
    """fw["flow"] (dbis/ufpnet/blocks/fast.py) -> the padded tensors of the kernel, and the parity bits."""
    bn = [st for st in flow if st[0] == "b"]
    cp = [st for st in flow if st[0] == "c"]
    n = len(cp)
    f16 = dict(dtype=torch.float16, device=dev)
    f32 = dict(dtype=torch.float32, device=dev)
    t = {k: torch.zeros(n, *s, **f16) for k, s in (("w1", (P, H)), ("w2", (H, H)), ("w3s", (H, P)), ("w3t", (H, P)))}
    t.update({k: torch.zeros(n, s, **f32) for k, s in (("b1", H), ("b2", H), ("b3s", P), ("b3t", P),
                                                       ("bae", P), ("bbe", P), ("bao", P), ("bbo", P))})
    par = 0
    for i, ((_, ae, ao, be, bo), (_, p, hd, nc, w1, b1, w2, b2, w3, b3)) in enumerate(zip(bn, cp)):
        par |= p << i
        t["bae"][i, :ne], t["bao"][i, :no], t["bbe"][i, :ne], t["bbo"][i, :no] = ae, ao, be, bo
        t["w1"][i, :w1.shape[0], :w1.shape[1]] = w1
        t["b1"][i, :b1.numel()] = b1.float()
        t["w2"][i, :w2.shape[0], :w2.shape[1]] = w2
        t["b2"][i, :b2.numel()] = b2.float()
        t["w3s"][i, :w3.shape[0], :nc] = w3[:, :nc]
        t["w3t"][i, :w3.shape[0], :nc] = w3[:, nc:]
        t["b3s"][i, :nc] = b3[:nc].float()
        t["b3t"][i, :nc] = b3[nc:].float()
        assert hd == cp[0][2] and 2 * hd <= H and max(ne, no) <= P
    return t, par, cp[0][2]


@torch.library.custom_op("dbis_ufpnet::kernel_flow", mutates_args=())
def kernel_flow(logits: torch.Tensor, var_logits: torch.Tensor, lbias: torch.Tensor, vbias: torch.Tensor,
                seed: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor,
                w3s: torch.Tensor, b3s: torch.Tensor, w3t: torch.Tensor, b3t: torch.Tensor, bae: torch.Tensor,
                bbe: torch.Tensor, bao: torch.Tensor, bbo: torch.Tensor, ne: int, no: int, hd: int, par: int,
                alpha: float, norm: float, bm: int, warps: int, noise: bool = True, s16: bool = False) -> torch.Tensor:
    b, kd, h, w = logits.shape
    cl = torch.channels_last
    logits = logits.contiguous(memory_format=cl)
    var_logits = var_logits.contiguous(memory_format=cl)
    out = torch.empty((b, kd, h, w), dtype=torch.float16, device=logits.device, memory_format=cl)
    n = b * h * w
    _flow_kernel[(triton.cdiv(n, bm),)](
        logits, lbias, var_logits, vbias, out, seed, w1, b1, w2, b2, w3s, b3s, w3t, b3t, bae, bbe, bao, bbo, n,
        LD=kd, KD=kd, NE=ne, NO=no, NV=ne + no, HD=hd, PAR=par, NST=w1.shape[0], NOISE=noise, S16=s16, ALPHA=alpha, NORM=norm, BM=bm, P=P, H=H,
        num_warps=warps)
    return out


@kernel_flow.register_fake
def _(logits, var_logits, lbias, vbias, seed, w1, b1, w2, b2, w3s, b3s, w3t, b3t, bae, bbe, bao, bbo, ne, no, hd,
      par, alpha, norm, bm, warps, noise=True, s16=False):
    return torch.empty(logits.shape, dtype=torch.float16, device=logits.device, memory_format=torch.channels_last)
