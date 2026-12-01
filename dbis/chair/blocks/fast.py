"""The inference path of dbisf-ChaIR (ChaIR(fast=True)): the network of dbis with the same weights, computed with
fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights): the state dict stays the one of dbis and the
  forward has no weight casts.
- float16, 3x3 convs with at most `triton_max_c` channels (default 64: the 1/1 and 1/2 stages): our Triton kernel
  (triton_conv.py) with the bias, the GELU and the residual add in its epilogue.
- float16: the depthwise 3x3 conv of every ResBlock (proj) with its bias and GELU in our Triton kernel (triton_dw.py),
  reading the realized GELU output of conv1; the Triton epilogues compute GELU by triton_gelu.py (erf to 1.5e-7).
  float32 (no autocast): cuDNN's depthwise conv, or nine shifted products under torch.compile.
- depth_channel_att: its BatchNorm folded into its 1x1 conv (float32, on the pooled vector), the 1x3 filter along the
  channel axis as three channel-shifted products (reflect at the ends) with gamma and beta merged into the taps; one
  pointwise kernel instead of unfold + sum.
- SFconv: gamma folded into the output 1x1 conv; the pooled sum as the sum of four pooled maps.
- The authors' coarse outputs (ConvsOut at 1/4 and 1/2, used only by the multi-scale training loss) are not computed;
  the nearest 0.5x input pyramid as strided slices (F.interpolate nearest at 0.5 takes every second pixel).
- The final residual is added to the float32 input, as under the authors' autocast.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC
from . import triton_dw as TD


@dataclass(frozen=True)
class Conv:
    """One conv of the plan: buffer names of its weight and bias, how it is applied, and (float16 3x3 convs) the buffer
    names of the weight and bias of the Triton kernel. act: 0 none, 1 ReLU, 2 GELU."""
    w: str
    b: str | None
    stride: int
    pad: int
    act: int
    transpose: bool = False
    groups: int = 1
    tw: str | None = None
    tb: str | None = None

    def triton_ok(self, fw, x):
        return self.tw is not None and fw.triton and TC.usable(x, getattr(fw, self.tw).shape[1])

    def __call__(self, fw, x, res=None, act=None):
        """act(conv(x) + bias) + res (act None: the conv's own)."""
        act = self.act if act is None else act
        if self.triton_ok(fw, x):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, act)
        w = getattr(fw, self.w)
        b = getattr(fw, self.b) if self.b else None
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad, 1, self.groups)
        y = _act(y, act)
        return y if res is None else y + res


def _act(y, act):
    return F.gelu(y) if act == 2 else F.relu(y) if act == 1 else y


class FastWeights(nn.Module):
    """The weights of one ChaIR in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=64, dw_shift=True, triton_dw=True):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self.dw_shift = dw_shift
        self.triton_dw = triton_dw and TD.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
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
                    conv.groups, tw, tb)

    def _basic(self, m):
        """BasicConv: conv (+ GELU); no BatchNorm in ChaIR's BasicConvs (norm=False everywhere)."""
        layers = list(m.main)
        assert not any(isinstance(x, nn.BatchNorm2d) for x in layers)
        return self._conv(layers[0], 2 if any(isinstance(x, nn.GELU) for x in layers) else 0)

    def _res(self, r):
        """ResBlock -> dict of its plan."""
        p = {"conv1": self._basic(r.conv1), "conv2": self._basic(r.conv2),
             "dw_w": self._t(r.proj.weight), "dw_b": self._t(r.proj.bias),
             "dw9": self._t(r.proj.weight.reshape(-1, 9).t().reshape(9, 1, -1, 1, 1)), "filter": False,
             "dwt": self._t(TD.weight(r.proj.weight), torch.float32), "dwt_b": self._t(r.proj.bias, torch.float32)}
        if isinstance(r.dyna_ch, nn.Identity):
            return p
        d, s = r.dyna_ch, r.sfconv
        bn = d.filter_bn
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        p.update(filter=True,
                 dc_w=self._t(d.conv.weight[:, :, 0, 0] * scale[:, None], torch.float32),
                 dc_b=self._t(bn.bias - bn.running_mean * scale, torch.float32),
                 dc_g=self._t(d.gamma.reshape(-1), torch.float32), dc_be=self._t(d.beta.reshape(-1), torch.float32),
                 sf=[self._conv(c[0], 2) for c in (s.convll, s.convl, s.convm, s.convh)],
                 fc_w=self._t(s.fc.weight[:, :, 0, 0], torch.float32), fc_b=self._t(s.fc.bias, torch.float32),
                 fcs_w=self._t(torch.cat([f.weight[:, :, 0, 0] for f in s.fcs]), torch.float32),
                 fcs_b=self._t(torch.cat([f.bias for f in s.fcs]), torch.float32),
                 out=self._conv(s.out, 0, s.out.weight * s.gamma.reshape(-1, 1, 1, 1),
                                s.out.bias * s.gamma.reshape(-1)))
        return p

    def _scm(self, s):
        m = list(s.main)
        ino = m[4]
        return ([self._basic(x) for x in m[:4]], self._t(ino.weight, torch.float32), self._t(ino.bias, torch.float32),
                ino.eps)


def _dw(fw, p, x):
    """GELU(depthwise 3x3 conv(x) + bias), the proj of a ResBlock."""
    if fw.dw_shift and torch.compiler.is_compiling():
        h, w = x.shape[-2:]
        xp = F.pad(x, (1, 1, 1, 1))
        k = getattr(fw, p["dw9"])
        acc = getattr(fw, p["dw_b"]).view(1, -1, 1, 1)
        for i in range(9):
            ky, kx = divmod(i, 3)
            acc = acc + xp[..., ky:ky + h, kx:kx + w] * k[i]
        return F.gelu(acc)
    return F.gelu(F.conv2d(x, getattr(fw, p["dw_w"]), getattr(fw, p["dw_b"]), 1, 1, 1, x.shape[1]))


def _mean(x):
    return x.float().mean((2, 3))


def _dyna_ch(fw, p, x):
    """depth_channel_att(x): a 1x3 filter along the channel axis per image (reflect at the ends), times gamma, plus
    x times beta."""
    f = torch.tanh(_mean(x) @ getattr(fw, p["dc_w"]).t() + getattr(fw, p["dc_b"]))      # [B, 3C] float32
    b, c = x.shape[:2]
    f = f.view(b, 3, c)
    g, be = getattr(fw, p["dc_g"]), getattr(fw, p["dc_be"])
    a0, a1, a2 = (f[:, 0] * g), (f[:, 1] * g + be), (f[:, 2] * g)
    xm = torch.cat([x[:, 1:2], x[:, :-1]], 1)            # channel c - 1 (reflect: 1 at c = 0)
    xq = torch.cat([x[:, 1:], x[:, -2:-1]], 1)           # channel c + 1 (reflect: C - 2 at c = C - 1)
    v = lambda t: t.view(b, c, 1, 1)                     # noqa: E731
    return (v(a0) * xm + v(a1) * x + v(a2) * xq).to(x.dtype)


def _sfconv(fw, p, x):
    ll = p["sf"][0](fw, x)
    lo = p["sf"][1](fw, ll)
    mi = p["sf"][2](fw, lo)
    hi = p["sf"][3](fw, mi)
    z = _mean(lo) + _mean(mi) + _mean(hi) + _mean(ll)
    z = z @ getattr(fw, p["fc_w"]).t() + getattr(fw, p["fc_b"])
    att = torch.softmax(z @ getattr(fw, p["fcs_w"]).t() + getattr(fw, p["fcs_b"]), dim=1)       # [B, 4C]
    b, c = x.shape[:2]
    ah, am, al, all_ = (t.reshape(b, c, 1, 1) for t in att.chunk(4, dim=1))
    mix = (hi * ah + mi * am + lo * al + ll * all_).to(x.dtype)
    return p["out"](fw, mix, res=x)                      # out(mix) * gamma + x (gamma folded into out)


def _resblock(fw, p, x):
    c1 = p["conv1"]
    if fw.triton_dw and TD.usable(x):
        # conv1's GELU in its epilogue (Triton) or one pointwise after cuDNN, so the dw kernel reads a realized map
        t = TD.dw3x3(c1(fw, x), getattr(fw, p["dwt"]), getattr(fw, p["dwt_b"]))
    else:
        t = _dw(fw, p, c1(fw, x))
    if p["filter"]:
        t = _sfconv(fw, p, _dyna_ch(fw, p, t))
    return p["conv2"](fw, t, res=x)


def _stage(fw, ps, x):
    for p in ps:
        x = _resblock(fw, p, x)
    return x


def _scm(fw, s, x):
    convs, w, b, eps = s
    for c in convs:
        x = c(fw, x)
    return F.instance_norm(x.float(), weight=getattr(fw, w), bias=getattr(fw, b), eps=eps).to(fw._dtype)


def forward(net, fw, x):
    """x: [B, 3, H, W] padded to a multiple of 4, float32 -> the full-resolution output (float32: the last residual is
    added to the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    x_2 = xh[..., ::2, ::2]
    x_4 = x_2[..., ::2, ::2]
    z2, z4 = _scm(fw, fw.scm[0], x_2), _scm(fw, fw.scm[1], x_4)
    st = fw.stem
    res1 = _stage(fw, fw.enc[0], st[0](fw, xh))
    res2 = _stage(fw, fw.enc[1], fw.fam[0](fw, torch.cat([st[1](fw, res1), z2], 1)))
    z = _stage(fw, fw.enc[2], fw.fam[1](fw, torch.cat([st[2](fw, res2), z4], 1)))
    z = _stage(fw, fw.dec[0], z)
    z = fw.convs[0](fw, torch.cat([st[3](fw, z), res2], 1))
    z = _stage(fw, fw.dec[1], z)
    z = fw.convs[1](fw, torch.cat([st[4](fw, z), res1], 1))
    z = _stage(fw, fw.dec[2], z)
    return st[5](fw, z).float() + x
