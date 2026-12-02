"""The inference path of dbisf-SFNet and dbisf-SFNetTLC (SFNet(fast=True)): the network of dbis with the same weights,
computed with fewer and cheaper kernels (the plan of dbisf-ChaIR, whose network descends from SFNet).

- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights): the state dict stays the one of dbis and the
  forward has no weight casts.
- float16, 3x3 convs with at most `triton_max_c` channels (default 64: the ResBlocks of the 1/1 and 1/2 stages): the
  Triton kernel of dbisf-ChaIR (triton_conv.py) with the bias, the GELU (conv1) and the residual add (conv2) in its
  epilogue.
- Gap and Patch_ap as one affine map each: Gap = x * (fscale_h + 1) + mean * (fscale_d - fscale_h - 1);
  Patch_ap = x * h + quadrant mean * (l - h), the quadrant means taken on a view (no rearrange copies). Both halves are
  written as one float16 channels_last map for conv2 (one fused pointwise under torch.compile). Statistics in float32.
- dynamic_filter: its BatchNorm folded into the 1x1 kernel predictor (float32, on the pooled vector); the unfold + sum
  of the low-pass filter as a depthwise conv with the per-image predicted kernel (reflect padding), float32 as the
  authors' autocast computes it; SFconv's pooled input low + high = x; high * a_h + low * a_l = x * a_h + low * (a_l - a_h).
- TLC (tlc=True): the local window mean (dbis WindowMean, cumulative sums in float32) in place of every mean above,
  except the kernel predictor of dynamic_filter, which is global in the authors' test mode too.
- The authors' coarse outputs (ConvsOut at 1/4 and 1/2, training loss only) are not computed; the nearest 0.5x input
  pyramid as strided slices (F.interpolate nearest at 0.5 takes every second pixel); SCM's InstanceNorm in float32.
- The final residual is added to the float32 input, as under the authors' autocast.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC
from .layers import WindowMean


@dataclass(frozen=True)
class Conv:
    """One conv of the plan: buffer names of its weight and bias, how it is applied, and (float16 3x3 convs) the buffer
    names of the weight and bias of the Triton kernel. act: 0 none, 2 GELU."""
    w: str
    b: str | None
    stride: int
    pad: int
    act: int
    transpose: bool = False
    tw: str | None = None
    tb: str | None = None

    def triton_ok(self, fw, x):
        return self.tw is not None and fw.triton and TC.usable(x, getattr(fw, self.tw).shape[1])

    def __call__(self, fw, x, res=None):
        """act(conv(x) + bias) + res."""
        if self.triton_ok(fw, x):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, self.act)
        w = getattr(fw, self.w)
        b = getattr(fw, self.b) if self.b else None
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad)
        y = F.gelu(y) if self.act == 2 else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one SFNet in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=64):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
        self.tlc = net.tlc
        b = self._basic
        self.stem = [b(m) for m in net.feat_extract]
        self.enc = [[self._res(r) for r in e.layers] for e in net.Encoder]
        self.dec = [[self._res(r) for r in d.layers] for d in net.Decoder]
        self.scm = [self._scm(s) for s in (net.SCM2, net.SCM1)]
        self.fam = [b(f.merge) for f in (net.FAM2, net.FAM1)]
        self.convs = [b(m) for m in net.Convs]

    def _t(self, x, dtype=None, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x, persistent=False)
        return name

    def _conv(self, conv, act, w=None, bias=None):
        w = conv.weight if w is None else w
        bias = conv.bias if bias is None else bias
        tr = isinstance(conv, nn.ConvTranspose2d)
        tw = tb = None
        ci, co = conv.in_channels, conv.out_channels
        if (self.triton and not tr and conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
                and conv.groups == 1 and bias is not None and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0
                and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(w), torch.float16, fmt=False)
            tb = self._t(bias, torch.float32)
        return Conv(self._t(w), self._t(bias) if bias is not None else None, conv.stride[0], conv.padding[0], act, tr,
                    tw, tb)

    def _basic(self, m):
        """BasicConv: conv (+ GELU)."""
        layers = list(m.main)
        return self._conv(layers[0], 2 if any(isinstance(x, nn.GELU) for x in layers) else 0)

    def _dyna(self, d):
        """dynamic_filter -> dict: BatchNorm folded into the kernel predictor; SFconv's 1x1 convs."""
        bn = d.bn
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        s = d.modulate
        return {"k": d.kernel_size, "g": d.group,
                "pw": self._t(d.conv.weight[:, :, 0, 0] * scale[:, None], torch.float32),
                "pb": self._t(bn.bias - bn.running_mean * scale, torch.float32),
                "fc_w": self._t(s.fc.weight, torch.float32, fmt=False), "fc_b": self._t(s.fc.bias, torch.float32),
                "fcs_w": self._t(torch.cat([f.weight for f in s.fcs]), torch.float32, fmt=False),
                "fcs_b": self._t(torch.cat([f.bias for f in s.fcs]), torch.float32),
                "out": self._conv(s.out, 0)}

    def _res(self, r):
        """ResBlock -> dict of its plan."""
        g, pa = r.global_ap, r.localap
        c = pa.channel // 4
        p = {"conv1": self._basic(r.conv1), "conv2": self._basic(r.conv2), "filter": r.filter,
             "g1": self._t((g.fscale_h + 1).view(1, -1, 1, 1), torch.float32, fmt=False),
             "g2": self._t((g.fscale_d - g.fscale_h - 1).view(1, -1, 1, 1), torch.float32, fmt=False),
             # Patch_ap: channel c * 4 + i * 2 + j of the stacked map = quadrant (i, j) of channel c
             "ph": self._t(pa.h.view(1, c, 2, 1, 2, 1), torch.float32, fmt=False),
             "pl": self._t((pa.l - pa.h).view(1, c, 2, 1, 2, 1), torch.float32, fmt=False),
             "ph4": self._t(pa.h.view(1, -1, 1, 1), torch.float32, fmt=False),
             "pl4": self._t((pa.l - pa.h).view(1, -1, 1, 1), torch.float32, fmt=False)}
        if r.filter:
            p["d3"], p["d5"] = self._dyna(r.dyna), self._dyna(r.dyna_2)
        return p

    def _scm(self, s):
        m = list(s.main)
        ino = m[4]
        return ([self._basic(x) for x in m[:4]], self._t(ino.weight, torch.float32), self._t(ino.bias, torch.float32),
                ino.eps)


_WM = WindowMean(80)


def _pool(fw, x):
    """x float32 -> the mean of the authors' pool: global [B, C, 1, 1], or TLC's local window mean [B, C, H, W]."""
    return _WM(x) if fw.tlc else x.mean((2, 3), keepdim=True)


def _gap(fw, p, a):
    a = a.float()
    return a * getattr(fw, p["g1"]) + _pool(fw, a) * getattr(fw, p["g2"])


def _patch(fw, p, b):
    b = b.float()
    n, c, hh, ww = b.shape
    h1, w1 = hh // 2, ww // 2
    if not fw.tlc:
        v = b.reshape(n, c, 2, h1, 2, w1)
        m = v.mean((3, 5), keepdim=True)
        return (v * getattr(fw, p["ph"]) + m * getattr(fw, p["pl"])).reshape(n, c, hh, ww)
    px = b.reshape(n, c, 2, h1, 2, w1).permute(0, 1, 2, 4, 3, 5).reshape(n, c * 4, h1, w1)
    out = px * getattr(fw, p["ph4"]) + _WM(px) * getattr(fw, p["pl4"])
    return out.reshape(n, c, 2, 2, h1, w1).permute(0, 1, 2, 4, 3, 5).reshape(n, c, hh, ww)


def _dyna(fw, d, x):
    """dynamic_filter(x) (x float16 or float32 [B, C, H, W]) -> the SFconv output in the compute precision."""
    k, g = d["k"], d["g"]
    n, c, h, w = x.shape
    xf = x.float()
    f = xf.mean((2, 3)) @ getattr(fw, d["pw"]).t() + getattr(fw, d["pb"])            # [B, G * k * k]
    f = torch.softmax(f.view(n, g, k * k), dim=-1)                                     # over the taps
    wt = f.repeat_interleave(c // g, dim=1).reshape(n * c, 1, k, k)
    xp = F.pad(xf, (k // 2,) * 4, mode="reflect").reshape(1, n * c, h + k - 1, w + k - 1)
    low = F.conv2d(xp, wt, groups=n * c).view(n, c, h, w)
    z = F.conv2d(_pool(fw, xf), getattr(fw, d["fc_w"]), getattr(fw, d["fc_b"]))
    att = torch.softmax(F.conv2d(z, getattr(fw, d["fcs_w"]), getattr(fw, d["fcs_b"])), dim=1)
    ah, al = att.chunk(2, dim=1)
    mix = (xf * ah + low * (al - ah)).to(fw._dtype).contiguous(memory_format=fw._fmt)
    return d["out"](fw, mix)


def _resblock(fw, p, x):
    t = p["conv1"](fw, x)
    c = t.shape[1] // 2
    a, b = t[:, :c], t[:, c:]
    if p["filter"]:
        a, b = _dyna(fw, p["d3"], a), _dyna(fw, p["d5"], b)
    u = torch.cat([_gap(fw, p, a), _patch(fw, p, b)], 1).to(fw._dtype).contiguous(memory_format=fw._fmt)
    return p["conv2"](fw, u, res=x)


def _stage(fw, ps, x):
    for p in ps:
        x = _resblock(fw, p, x)
    return x


def _scm(fw, s, x):
    convs, w, b, eps = s
    for c in convs:
        x = c(fw, x)
    y = F.instance_norm(x.float(), weight=getattr(fw, w), bias=getattr(fw, b), eps=eps)
    return y.to(fw._dtype).contiguous(memory_format=fw._fmt)


def _cat(fw, ts):
    return torch.cat(ts, 1).contiguous(memory_format=fw._fmt)


def forward(net, fw, x):
    """x: [B, 3, H, W] padded to a multiple of 8, float32 -> the full-resolution output (float32: the last residual is
    added to the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    x_2 = xh[..., ::2, ::2]
    x_4 = x_2[..., ::2, ::2]
    z2, z4 = _scm(fw, fw.scm[0], x_2), _scm(fw, fw.scm[1], x_4)
    st = fw.stem
    res1 = _stage(fw, fw.enc[0], st[0](fw, xh))
    res2 = _stage(fw, fw.enc[1], fw.fam[0](fw, _cat(fw, [st[1](fw, res1), z2])))
    z = _stage(fw, fw.enc[2], fw.fam[1](fw, _cat(fw, [st[2](fw, res2), z4])))
    z = _stage(fw, fw.dec[0], z)
    z = fw.convs[0](fw, _cat(fw, [st[3](fw, z), res2]))
    z = _stage(fw, fw.dec[1], z)
    z = fw.convs[1](fw, _cat(fw, [st[4](fw, z), res1]))
    z = _stage(fw, fw.dec[2], z)
    return st[5](fw, z).float() + x
