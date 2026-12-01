"""dbisf: the one-pass shift-mean attention of fastattn.py as one Triton kernel (CUDA only; fastattn.py is the plain
PyTorch version of the same function and the reference of this one).

One program: one head, two query rows of an 8 x 8 query block (16 queries). Their keys are 16 rows x 22 columns of the
circularly padded key map (padded to 32 columns): scores [16, 512] with one tensor-core product, the bias of each
neighbour offset and the authors' -100 across the frame border, one exponential per neighbour (referred to the row
maximum minus 64: window sums stay inside float32 while the window maxima of a query lie within ~150 of each
other; the bottleneck, where they do not, runs fastattn's exact path). The 8 x 8 box sums of the 15 x 15
neighbourhood (the 64 window sums Z of each query) and their "full" box sums (each key's sum of 1 / Z over the windows
that hold it) are four small products with 0/1 band matrices (TF32 in float16 mode, IEEE float32 in float32 mode),
then one product with the values. Nothing of size queries x keys leaves the registers.
"""
import os

import torch

QC = int(os.environ.get("STO_QC", "8"))      # query columns per program: 8 (one block) or 16 (two blocks)
CFG = {"num_warps": int(os.environ.get("STO_NW", "4")), "num_stages": int(os.environ.get("STO_NS", "1"))}

try:
    import triton
    import triton.language as tl
except ImportError:          # pragma: no cover
    triton = None


if triton is not None:
    @triton.jit
    def _sto_kernel(Q, K, V, O, BIAS, H, W, Hp, Wp, C, nby, nbxp,
                    D: tl.constexpr, QC: tl.constexpr, CW: tl.constexpr, PREC: tl.constexpr, LOWP: tl.constexpr):
        # one program: one head, query rows 2 ip, 2 ip + 1 of a block row, QC query columns (QC / 8 blocks)
        NQ: tl.constexpr = 2 * QC
        pid = tl.program_id(0)
        head = tl.program_id(1)
        ip = pid % 4
        blk = pid // 4
        bxp = blk % nbxp
        t = blk // nbxp
        by = t % nby
        b = t // nby
        dd = tl.arange(0, D)
        qi = tl.arange(0, NQ)
        il, jq = qi // QC, qi % QC
        qoff = ((b * H + by * 8 + 2 * ip + il) * W + bxp * QC + jq) * C + head * D
        q = tl.load(Q + qoff[:, None] + dd[None, :])                                   # [NQ, D]
        kk = tl.arange(0, 512)
        ry, rx = kk // 32, kk % 32                                                     # 16 key rows x 32 columns
        kval = rx < QC + 14
        koff = ((b * Hp + by * 8 + 2 * ip + ry) * Wp + bxp * QC + rx) * C + head * D
        kt = tl.load(K + koff[None, :] + dd[:, None], mask=kval[None, :], other=0.0)  # [D, 512]
        s = tl.dot(q, kt, input_precision=PREC)                                         # [NQ, 512] float32
        dy = ry[None, :] - il[:, None]
        dx = rx[None, :] - jq[:, None]
        nb = (dy >= 0) & (dy < 15) & (dx >= 0) & (dx < 15) & kval[None, :]
        bias = tl.load(BIAS + head * 225 + dy * 15 + dx, mask=nb, other=0.0)
        ar = by * 8 + 2 * ip + ry - 7
        ac = bxp * QC + rx - 7
        wrapped = ((ar < 0) | (ar >= H) | (ac < 0) | (ac >= W)).to(tl.float32)
        s = s + bias - 100.0 * wrapped[None, :]
        s = tl.where(nb, s, float("-inf"))
        m = tl.max(s, 1)
        e = tl.exp(s - (m[:, None] - 64.0))                                              # 0 off the neighbourhood
        # band matrices: MX[rx, c] = c <= rx < c + 8 (c < QC + 7: window start columns); MY[r, a] = a <= r < a + 8
        r32 = tl.arange(0, 32)
        rc = tl.arange(0, CW)
        r16 = tl.arange(0, 16)
        mx = ((rc[None, :] <= r32[:, None]) & (r32[:, None] < rc[None, :] + 8) & (rc[None, :] < QC + 7)).to(tl.float32)
        my = ((r16[None, :] <= r16[:, None]) & (r16[:, None] < r16[None, :] + 8)).to(tl.float32)
        zx = tl.dot(tl.reshape(e, (NQ * 16, 32)), mx, input_precision=PREC)            # (q, ry) x c
        zt = tl.reshape(tl.permute(tl.reshape(zx, (NQ, 16, CW)), (0, 2, 1)), (NQ * CW, 16))  # (q, c) x ry
        z = tl.dot(zt, my, input_precision=PREC)                                        # (q, c) x a: window sums
        tq = tl.arange(0, NQ * CW)
        qq = tq // CW
        cc = tq % CW
        ilq, jqq = qq // QC, qq % QC
        ok = ((r16[None, :] >= ilq[:, None]) & (r16[None, :] < ilq[:, None] + 8)
              & (cc[:, None] >= jqq[:, None]) & (cc[:, None] < jqq[:, None] + 8))
        rz = tl.where(ok, 1.0 / (tl.maximum(z, 1e-30) * 64.0), 0.0)
        c1 = tl.dot(rz, tl.trans(my), input_precision=PREC)                             # (q, c) x ry
        c1 = tl.reshape(tl.permute(tl.reshape(c1, (NQ, CW, 16)), (0, 2, 1)), (NQ * 16, CW))  # (q, ry) x c
        cw = tl.dot(c1, tl.trans(mx), input_precision=PREC)                             # (q, ry) x rx
        w = e * tl.reshape(cw, (NQ, 512))
        vv = tl.load(V + koff[:, None] + dd[None, :], mask=kval[:, None], other=0.0)  # [512, D]
        if LOWP:
            o = tl.dot(w.to(vv.dtype), vv)
        else:
            o = tl.dot(w, vv, input_precision=PREC)
        tl.store(O + qoff[:, None] + dd[None, :], o.to(O.dtype.element_ty))


def _pad(t, win):
    p = win - 1
    t = torch.cat([t[:, -p:], t, t[:, :p]], 1)
    return torch.cat([t[:, :, -p:], t, t[:, :, :p]], 2).contiguous()


@torch.library.custom_op("dbisf_stoformer::attn", mutates_args=())
def _attn_op(q: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor, bias: torch.Tensor, heads: int) -> torch.Tensor:
    B, H, W, C = q.shape
    o = torch.empty_like(q)
    low = q.dtype != torch.float32
    qc = QC if W % QC == 0 else 8
    grid = (B * (H // 8) * (W // qc) * 4, heads)
    _sto_kernel[grid](q, kp, vp, o, bias, H, W, H + 14, W + 14, C, H // 8, W // qc,
                      D=C // heads, QC=qc, CW=16 if qc == 8 else 32, PREC="tf32" if low else "ieee", LOWP=low, **CFG)
    return o


@_attn_op.register_fake
def _(q, kp, vp, bias, heads):
    return torch.empty_like(q)


def available(x):
    return triton is not None and x.is_cuda


def sto_attention_tri(q, k, v, bias_table, win, heads):
    """As fastattn.sto_attention (win = 8, head width 32): q (scaled), k, v [B, H, W, C] -> [B, H*W, C]."""
    B, H, W, C = q.shape
    assert win == 8 and C // heads == 32, (win, C, heads)
    from .fastattn import _tables
    rel = _tables(win, q.device)[3]
    bias = bias_table[rel].t().float().contiguous()                                    # [heads, 225]
    dt = q.dtype
    k, v = k.to(dt), v.to(dt)
    o = _attn_op(q.contiguous(), _pad(k, win), _pad(v, win), bias, heads)
    return o.view(B, H * W, C)
