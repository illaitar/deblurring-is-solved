"""The inference path of dbisf-RT-Focuser (RTFocuser(fast=True)): the network of dbis with the same weights, computed
with fewer and cheaper kernels.

- BatchNorm (eval) folded wherever that is exact: into the conv before it (conv -> BN -> ReLU), and into the 1x1 conv
  after it (GELU -> BN -> 1x1). A BN before a zero-padded k x k conv is not folded (the padding would change), it stays
  an affine step that torch.compile fuses into the GELU before it.
- MLIA: each 1x1 branch (conv -> BN -> ReLU, folded) is applied to its input at the input's own scale, before the
  nearest upsampling (nearest copies values, so the result is the same), and after the nearest subsampling; the
  branches of one source map at its own scale for all finer targets are one conv (weights concatenated).
- Nearest 0.5x is a strided slice; the XFuse grouped 3x3 conv over [fused, upsampled] is two convs, one per group.
- The last BN of the last XFuse block folded into Conv_1x1.
- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers (FastWeights), so the state dict stays the one of dbis.
- Optional Triton kernels (triton_mlp.py) for the 1x1 -> GELU -> 1x1 MLPs: the 4x-wide hidden map stays on chip.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import triton_mlp as TM
except Exception:                 # pragma: no cover
    TM = None


def _bn(bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return s, bn.bias - bn.running_mean * s


def _fold_out(conv, bn):
    """conv (any bias) -> BN: weight * s per output channel, bias * s + t."""
    s, t = _bn(bn)
    w = conv.weight * s.view(-1, 1, 1, 1)
    b = (conv.bias * s + t) if conv.bias is not None else t
    return w, b


def _fold_in(bn, conv):
    """BN -> 1x1 conv: the conv's weight times s per input channel, bias + W @ t."""
    s, t = _bn(bn)
    w = conv.weight
    b = conv.bias if conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
    return w * s.view(1, -1, 1, 1), b + (w[:, :, 0, 0] @ t)


def _up(x, f):
    return x if f == 1 else F.interpolate(x, scale_factor=f)            # nearest


def _sub(x, f):
    return x if f == 1 else x[..., ::f, ::f]                             # nearest 1/f


class FastWeights(nn.Module):
    """Folded weights of one RTFocuser in one precision and layout."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=32):
        super().__init__()
        self._tmax = triton_max_c
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = bool(triton and TM is not None and TM.AVAILABLE and dtype == torch.float16 and channels_last)
        t = self._t
        w, b = _fold_out(net.stem.conv[0], net.stem.conv[1])
        self.stem = (t(w), t(b))
        self.enc = [self._ld(getattr(net, f"encoder{i}")) for i in range(1, 6)]
        self.msf = [self._mlia(m) for m in (net.Msf_1, net.Msf_2, net.Msf_4, net.Msf_8)]      # target scale 0..3
        self.up = [self._upc(u) for u in (net.Up2, net.Up3, net.Up4, net.Up5)]                 # into scale 0..3
        self.xf = [self._xf(x) for x in (net.Up_conv2, net.Up_conv3, net.Up_conv4, net.Up_conv5)]
        last = net.Up_conv2.conv2[8]
        w, b = _fold_in(last, net.Conv_1x1)
        self.head = (t(w), t(b))
        self.xf[0]["out_affine"] = None                                  # folded into the head
        # MLIA branches grouped by source map j: one conv at j's scale for every target s <= j
        self.branch = []
        for j in range(4):
            ws, bs, sizes = [], [], []
            for s in range(j + 1):
                bw, bb = self._mlia_branch[s][j]
                ws.append(bw)
                bs.append(bb)
                sizes.append(bw.shape[0])
            self.branch.append((t(torch.cat(ws)), t(torch.cat(bs)), sizes))
        self.branch_sub = {(s, j): (t(self._mlia_branch[s][j][0]), t(self._mlia_branch[s][j][1]))
                           for s in range(4) for j in range(s)}
        del self._mlia_branch

    def _t(self, x, dtype=None):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x, persistent=False)
        return name

    def g(self, name):
        return getattr(self, name)

    def _mlp(self, seq, i0):
        """seq[i0:i0+6] = 1x1, GELU, BN, 1x1, GELU, BN -> torch-path tensors (the middle BN folded)."""
        return self._mlp_from(seq[i0].weight, seq[i0].bias, seq[i0 + 2], seq[i0 + 3], seq[i0 + 5], None)

    def _tt(self, vs):
        return [self._t(v, v.dtype) for v in vs]

    def _ld(self, ld):
        t = self._t
        items = []
        for it in ld.block:
            res = it[0]
            dw, bn_a = res.fn[0], res.fn[2]
            sa, ta = _bn(bn_a)
            sn = res.denoiser
            sd, td = _bn(sn.bn)
            k = dw.kernel_size[0]
            ksh = sn.kernel * sd.view(-1, 1, 1, 1)                      # [C, 1, 3, 3]
            pad = (k - 3) // 2
            ksh = F.pad(ksh, (pad, pad, pad, pad))                       # centred in k x k: the same conv
            w2 = torch.stack([dw.weight, ksh], 1).reshape(-1, 1, k, k)  # [2C, 1, k, k]: (main, sharp) per channel
            b2 = torch.stack([dw.bias, torch.zeros_like(dw.bias)], 1).reshape(-1)
            d = {"dw": t(dw.weight), "dwb": t(dw.bias), "sh": t(sn.kernel * sd.view(-1, 1, 1, 1)), "k": k,
                 "dw2": t(w2), "dw2b": t(b2),
                 "sa": t(sa.view(1, -1, 1, 1)), "c": t((ta + td).view(1, -1, 1, 1))}
            d.update(self._mlp(it, 1))
            if self.triton and dw.in_channels <= self._tmax and k == 3:
                w2m, b2m = _fold_in(it[3], it[4])
                s2, t2 = _bn(it[6])
                d["ld"] = self._tt(TM.prep_ld(dw.weight, dw.bias, sn.kernel * sd.view(-1, 1, 1, 1), sa, ta + td,
                                              it[1].weight, it[1].bias, w2m, b2m, s2, t2))
            items.append(d)
        w, b = _fold_out(ld.up.conv[0], ld.up.conv[1])
        return items, (t(w), t(b))

    def _mlia(self, m):
        if not hasattr(self, "_mlia_branch"):
            self._mlia_branch = []
        self._mlia_branch.append([_fold_out(br[0], br[1]) for br in m.branches])
        t = self._t
        w, b = _fold_out(m.fusion_conv[0], m.fusion_conv[1])
        ca = m.channel_attention
        return {"fw": t(w), "fb": t(b), "a1": t(ca[1].weight), "a2": t(ca[3].weight)}

    def _upc(self, u):
        w, b = _fold_out(u.up[1], u.up[2])
        return (self._t(w), self._t(b))

    def _xf(self, x):
        t = self._t
        g = x.conv[0]
        ci = g.in_channels
        h = ci // 2
        e, ee = _bn(x.conv[2])
        d = {"g1w": t(g.weight[:h]), "g1b": t(g.bias[:h]), "g2w": t(g.weight[h:]), "g2b": t(g.bias[h:]),
             "e_s": t(e.view(1, -1, 1, 1)), "e_t": t(ee.view(1, -1, 1, 1))}
        # BN_e (after the grouped conv's GELU) folded into the first 1x1 of the MLP
        c1 = x.conv[3]
        w1, b1 = _fold_in(x.conv[2], c1)
        m1 = self._mlp_from(w1, b1, x.conv[5], x.conv[6], x.conv[8], h)
        c2 = x.conv2[0]
        s_h, t_h = _bn(x.conv2[2])
        w1b, b1b = _fold_in(x.conv2[2], x.conv2[3])
        m2 = self._mlp_from(w1b, b1b, x.conv2[5], x.conv2[6], x.conv2[8], x.conv2[3].in_channels)
        d.update({"m1": m1, "c2w": t(c2.weight), "c2b": t(c2.bias), "m2": m2, "out_affine": True,
                  "co": c2.out_channels})
        return d

    def _mlp_from(self, w1, b1, bn1, c2, bn2, split):
        w2, b2 = _fold_in(bn1, c2)
        s, tt = _bn(bn2)
        t = self._t
        d = {"w1": t(w1), "b1": t(b1), "w2": t(w2), "b2": t(b2), "s": t(s.view(1, -1, 1, 1)), "tt": t(tt.view(1, -1, 1, 1))}
        if self.triton and split is not None and c2.out_channels <= self._tmax:
            d["tri"] = self._tt(TM.prep_mlp(w1, b1, w2, b2, s, tt, split))
        return d


def mlp(fw, d, x, res=None, affine=True):
    """1x1 -> GELU -> 1x1 (BN between folded) -> GELU -> BN (affine) [+ res]."""
    h = F.gelu(F.conv2d(x, fw.g(d["w1"]), fw.g(d["b1"])))
    y = F.gelu(F.conv2d(h, fw.g(d["w2"]), fw.g(d["b2"])))
    if affine:
        y = y * fw.g(d["s"]) + fw.g(d["tt"])
    return y if res is None else y + res


def ld_block(fw, blk, x, merge_dw=False):
    items, (uw, ub) = blk
    for d in items:
        if "ld" in d and TM.usable(x):
            x = TM.ld_item(x, *(fw.g(n) for n in d["ld"]))
            continue
        k = d["k"]
        c = x.shape[1]
        if merge_dw:
            o = F.conv2d(x, fw.g(d["dw2"]), fw.g(d["dw2b"]), padding=k // 2, groups=c)
            o = o.unflatten(1, (c, 2))
            u = F.gelu(o[:, :, 0]) * fw.g(d["sa"]) + o[:, :, 1] + x + fw.g(d["c"])
        else:
            a = F.conv2d(x, fw.g(d["dw"]), fw.g(d["dwb"]), padding=k // 2, groups=c)
            s = F.conv2d(x, fw.g(d["sh"]), None, padding=1, groups=c)
            u = F.gelu(a) * fw.g(d["sa"]) + s + x + fw.g(d["c"])
        x = mlp(fw, d, u)
    return F.relu(F.conv2d(x, fw.g(uw), fw.g(ub), padding=1))


def mlia(fw, s, br_native, xs):
    """Target scale s: branch maps of the four sources (native-scale convs for j >= s, upsampled; subsampled inputs for
    j < s), concatenated, fusion conv, SE."""
    parts = []
    for j in range(4):
        if j >= s:
            parts.append(_up(br_native[j][s], 2 ** (j - s)))
        else:
            w, b = fw.branch_sub[(s, j)]
            parts.append(F.relu(F.conv2d(_sub(xs[j], 2 ** (s - j)), fw.g(w), fw.g(b))))
    m = fw.msf[s]
    f = F.relu(F.conv2d(torch.cat(parts, 1), fw.g(m["fw"]), fw.g(m["fb"]), padding=1))
    a = f.mean((2, 3), keepdim=True)
    a = torch.sigmoid(F.conv2d(F.relu(F.conv2d(a, fw.g(m["a1"]))), fw.g(m["a2"])))
    return f, a


def _g1(fw, d, fa):
    """The first group of XFuse's grouped conv on the MLIA output f * a (SE weights a per channel): at batch 1 the
    channel weights go into the conv weights (exact: per-input-channel scale), so f * a is not written."""
    f, a = fa
    if f.shape[0] == 1:
        return F.conv2d(f, fw.g(d["g1w"]) * a.view(1, -1, 1, 1).to(f.dtype), fw.g(d["g1b"]), padding=1)
    return F.conv2d(f * a, fw.g(d["g1w"]), fw.g(d["g1b"]), padding=1)


def xfuse(fw, d, fa, u, skip):
    if "tri" in d["m1"] and TM.usable(fa[0]):
        a = _g1(fw, d, fa)
        b = F.conv2d(u, fw.g(d["g2w"]), fw.g(d["g2b"]), padding=1)
        y = TM.mlp(a, b, *(fw.g(n) for n in d["m1"]["tri"]), d["co"], True)
        z = F.conv2d(torch.cat((y, skip), 1), fw.g(d["c2w"]), fw.g(d["c2b"]), padding=1)
        return TM.mlp(z, None, *(fw.g(n) for n in d["m2"]["tri"]), d["co"], d["out_affine"] is not None)
    a = F.gelu(_g1(fw, d, fa))
    b = F.gelu(F.conv2d(u, fw.g(d["g2w"]), fw.g(d["g2b"]), padding=1))
    y = mlp(fw, d["m1"], torch.cat((a, b), 1))
    y = F.gelu(F.conv2d(torch.cat((y, skip), 1), fw.g(d["c2w"]), fw.g(d["c2b"]), padding=1))
    return mlp(fw, d["m2"], y, affine=d["out_affine"] is not None)


def up_conv(fw, p, x):
    w, b = p
    return F.relu(F.conv2d(F.interpolate(x, scale_factor=2, mode="bilinear"), fw.g(w), fw.g(b), padding=1))


def forward(fw, x, merge_dw=False):
    """x: [B, 3, H, W] float32, padded to a multiple of 16 -> float32 output (sigmoid of the head + the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    o = [xh]
    for _ in range(3):
        o.append(o[-1][..., ::2, ::2])
    w, b = fw.stem
    h = F.relu(F.conv2d(xh, fw.g(w), fw.g(b), padding=1))
    xs = [ld_block(fw, fw.enc[0], h, merge_dw)]
    for i in range(1, 5):
        xs.append(ld_block(fw, fw.enc[i], F.max_pool2d(xs[-1], 2, 2), merge_dw))
    br = []
    for j in range(4):
        w, b, sizes = fw.branch[j]
        br.append(F.relu(F.conv2d(xs[j], fw.g(w), fw.g(b))).split(sizes, 1))
    fs = [mlia(fw, s, br, xs) for s in range(4)]
    d = xs[4]
    for s in (3, 2, 1, 0):
        u = up_conv(fw, fw.up[s], d)
        d = xfuse(fw, fw.xf[s], fs[s], u, o[s])
    w, b = fw.head
    return torch.sigmoid(F.conv2d(d, fw.g(w), fw.g(b)) + x)
