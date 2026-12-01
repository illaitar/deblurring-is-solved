"""dbisf: UFPNet's kernel code and flow kernel prior in one Triton kernel (for AdaRevD's fast path, fast.py).

From the code head's two output maps (logits and var logits, [1, DP, H, W], DP = 368 >= k*k = 361, any of the two
contiguous memory formats) to the per-pixel blur kernels [H*W, DP] float16 (columns past k*k zero), per pixel:
softmax over the k*k logits, standardisation (unbiased std, as torch.std), var = mean of the sigmoids, code =
code * sqrt(1 - var^2) + N(0, 1) * var (Philox normals of Triton, seeded from torch's RNG), then FKP's sample(): the
batch norms as affine maps, the five masked couplings (s and t nets: tanh / relu MLPs 361 -> 25 -> 25 -> 361, matrix
products with float16 inputs and float32 accumulation, everything else in float32), sigmoid and rescaling. A block
of BM pixels keeps its whole [BM, 512] code in registers through all five couplings: the maps are read once and the
kernels written once, instead of ~20 passes of the [H*W, 361] float32 intermediates (1.3 GB per 720p frame) through
memory.
"""
import os

import torch
import triton
import triton.language as tl

DW, HH = 512, 32                       # padded code width (power of two >= k*k), padded hidden width (>= 25)
BM = int(os.environ.get("DBISF_KP_BM", "16"))
NW = int(os.environ.get("DBISF_KP_NW", "8"))


@triton.jit
def _tanh(h):
    return 1.0 - 2.0 / (tl.exp(2.0 * h) + 1.0)


@triton.jit
def _kprior(L, V, s_row, s_col, K, SEED, W1S, W1T, B1S, B1T, W2S, W2T, B2S, B2T, W3S, W3T, B3S, B3T, MSK, BNA, BNB,
            A0, B0, N, alpha, norm, zs, D: tl.constexpr, DP: tl.constexpr, DW: tl.constexpr, HH: tl.constexpr,
            BM: tl.constexpr, NCOUP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < N
    cols = tl.arange(0, DW)
    cm = cols < D
    hc = tl.arange(0, HH)
    msk = rm[:, None] & cm[None, :]
    off = rows[:, None] * s_row + cols[None, :] * s_col
    lg = tl.load(L + off, mask=msk, other=0.0).to(tl.float32)
    lg = tl.where(cm[None, :], lg, -float("inf"))
    v = tl.load(V + off, mask=msk, other=0.0).to(tl.float32)
    var = tl.sum(tl.where(cm[None, :], 1.0 / (1.0 + tl.exp(-v)), 0.0), axis=1) / D
    m = tl.max(lg, axis=1)
    e = tl.exp(lg - m[:, None])
    p = e / tl.sum(e, axis=1)[:, None]
    std = tl.sqrt((tl.sum(p * p, axis=1) - 1.0 / D) / (D - 1))
    z = tl.randn(tl.load(SEED), rows[:, None] * DW + cols[None, :]) * zs
    u = (p - 1.0 / D) * (tl.sqrt(1.0 - var * var) / std)[:, None] + z * var[:, None]
    u = u * tl.load(A0 + cols)[None, :] + tl.load(B0 + cols)[None, :]
    u = tl.where(cm[None, :], u, 0.0)
    for j in range(NCOUP):
        o1 = j * DW * HH + cols[:, None] * HH + hc[None, :]
        o2 = j * HH * HH + hc[:, None] * HH + hc[None, :]
        o3 = j * HH * DW + hc[:, None] * DW + cols[None, :]
        u16 = u.to(tl.float16)
        hs = tl.dot(u16, tl.load(W1S + o1)) + tl.load(B1S + j * HH + hc)[None, :]
        ht = tl.dot(u16, tl.load(W1T + o1)) + tl.load(B1T + j * HH + hc)[None, :]
        hs = _tanh(tl.dot(_tanh(hs).to(tl.float16), tl.load(W2S + o2)) + tl.load(B2S + j * HH + hc)[None, :])
        ht = tl.maximum(tl.dot(tl.maximum(ht, 0.0).to(tl.float16), tl.load(W2T + o2)) +
                        tl.load(B2T + j * HH + hc)[None, :], 0.0)
        ls = tl.dot(hs.to(tl.float16), tl.load(W3S + o3)) + tl.load(B3S + j * DW + cols)[None, :]
        t = tl.dot(ht.to(tl.float16), tl.load(W3T + o3)) + tl.load(B3T + j * DW + cols)[None, :]
        mk = tl.load(MSK + j * DW + cols)[None, :]
        u = u * mk + (1.0 - mk) * (u * tl.exp(ls) + t)
        u = u * tl.load(BNA + j * DW + cols)[None, :] + tl.load(BNB + j * DW + cols)[None, :]
    x = 1.0 / (1.0 + tl.exp(-u))
    kv = tl.where(cm[None, :], (x - alpha) / (1.0 - 2.0 * alpha) * norm, 0.0)
    tl.store(K + rows[:, None] * DP + cols[None, :], kv.to(tl.float16), mask=rm[:, None] & (cols < DP)[None, :])


def tables(prior, device):
    """Stacked, zero-padded weights of FKP for _kprior, from KernelPrior (dbis/adarevd/blocks/kernel_prior.py)."""
    from .blocks.kernel_prior import FlowBatchNorm
    D = prior.base_dist_mean.numel()
    assert D <= DW
    mods = list(reversed(prior.net))          # BN4, C4, BN3, C3, ..., BN0, C0
    assert isinstance(mods[0], FlowBatchNorm)

    def bn(m):
        sc = torch.exp(-m.log_gamma) * torch.sqrt(m.running_var + m.eps)
        return sc, m.running_mean - m.beta * sc
    z = lambda *s: torch.zeros(*s, device=device, dtype=torch.float32)  # noqa: E731
    cps = [m for m in mods if not isinstance(m, FlowBatchNorm)]
    bns = [m for m in mods if isinstance(m, FlowBatchNorm)]
    nc = len(cps)
    t = dict(w1s=z(nc, DW, HH), w1t=z(nc, DW, HH), b1s=z(nc, HH), b1t=z(nc, HH), w2s=z(nc, HH, HH), w2t=z(nc, HH, HH),
             b2s=z(nc, HH), b2t=z(nc, HH), w3s=z(nc, HH, DW), w3t=z(nc, HH, DW), b3s=z(nc, DW), b3t=z(nc, DW),
             msk=z(nc, DW), bna=z(nc, DW), bnb=z(nc, DW), a0=z(DW), b0=z(DW))
    a, b = bn(bns[0])
    t["a0"][:D], t["b0"][:D] = a, b
    for j, m in enumerate(cps):
        s, tn = m.s_net, m.t_net
        hs = s[0].weight.shape[0]
        assert hs <= HH and len(s) == 5
        t["w1s"][j, :D, :hs] = (s[0].weight * m.mask.view(1, -1)).t()
        t["w1t"][j, :D, :hs] = (tn[0].weight * m.mask.view(1, -1)).t()
        t["b1s"][j, :hs], t["b1t"][j, :hs] = s[0].bias, tn[0].bias
        t["w2s"][j, :hs, :hs], t["w2t"][j, :hs, :hs] = s[2].weight.t(), tn[2].weight.t()
        t["b2s"][j, :hs], t["b2t"][j, :hs] = s[2].bias, tn[2].bias
        t["w3s"][j, :hs, :D], t["b3s"][j, :D] = s[4].weight.t(), s[4].bias
        t["w3t"][j, :hs, :D], t["b3t"][j, :D] = tn[4].weight.t(), tn[4].bias
        t["msk"][j, :D] = m.mask
        if j + 1 < nc:
            a, b = bn(bns[j + 1])
            t["bna"][j, :D], t["bnb"][j, :D] = a, b
        else:
            t["bna"][j, :D] = 1.0
    t = {k: (v.half() if k[0] == "w" else v).contiguous() for k, v in t.items()}
    t.update(D=D, alpha=float(prior.alpha), norm=float(prior.normalization))
    return t


W_ORDER = ("w1s", "w1t", "b1s", "b1t", "w2s", "w2t", "b2s", "b2t", "w3s", "w3t", "b3s", "b3t", "msk", "bna", "bnb",
           "a0", "b0")


@torch.library.custom_op("dbisf_adarevd::kernel_prior", mutates_args=())
def kernel_prior(logits: torch.Tensor, varl: torch.Tensor, seed: torch.Tensor, ws: list[torch.Tensor], d: int,
                 alpha: float, norm: float, zs: float = 1.0) -> torch.Tensor:
    b, dp, h, w = logits.shape
    assert b == 1 and varl.shape == logits.shape and varl.stride() == logits.stride()
    assert logits.stride(2) == w * logits.stride(3), "logits: NCHW or NHWC contiguous"
    n = h * w
    out = torch.empty((n, dp), device=logits.device, dtype=torch.float16)
    _kprior[(triton.cdiv(n, BM),)](logits, varl, logits.stride(3), logits.stride(1), out, seed, *ws, n, alpha, norm, zs,
                                   D=d, DP=dp, DW=DW, HH=HH, BM=BM, NCOUP=ws[0].shape[0], num_warps=NW, num_stages=1)
    return out


@kernel_prior.register_fake
def _(logits, varl, seed, ws, d, alpha, norm, zs=1.0):
    b, dp, h, w = logits.shape
    return logits.new_empty((h * w, dp), dtype=torch.float16)


def run(t, logits, varl, zs=1.0):
    """logits, varl [1, DP, H, W] -> kernels [H*W, DP] float16 (zs: scale of the noise, 1 = the authors' test)."""
    seed = torch.randint(0, 2 ** 31 - 1, (1,), device=logits.device, dtype=torch.int64).to(torch.int32)
    return kernel_prior(logits, varl, seed, [t[k] for k in W_ORDER], t["D"], t["alpha"], t["norm"], zs)
