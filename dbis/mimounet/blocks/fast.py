"""The inference path of dbisf-MIMO-UNet* (MIMOUNet(fast=True)): the network of dbis with the same weights, computed
with fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), in channels_last, made once per
  device and precision as non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis
  and the forward has no weight casts.
- float16: the 3x3 convs of the ResBlocks, the FAM and the AFF at full resolution (32 channels) run in our Triton kernel
  (triton_conv.py) with the bias, the ReLU and the residual add in the conv's epilogue, so a ResBlock is two kernels
  instead of four. At 64 and 128 channels cuDNN plus the epilogue that torch.compile fuses is as fast or faster
  (MIMO-UNet compiled at 1280x720: Triton up to 32 channels 17.8 ms, up to 64 18.1, up to 128 19.2, none 19.6).
- AFF: its 1x1 conv over the concatenation [x1, x2, x4] is split by input and applied to each input at its own scale
  before the nearest upsampling (both are linear and nearest upsampling copies values, so it is the same function; the
  coarse parts cost a quarter and a sixteenth). The 1/1-scale input of the 1/2-scale AFF is subsampled (the authors'
  nearest 0.5x) before its conv instead of after.
- The authors' coarse outputs (ConvsOut at 1/4 and 1/2, used only by the multi-scale training loss) are not computed.
- The final residual is added to the float32 input, as under the authors' autocast.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC


@dataclass(frozen=True)
class Conv:
    """One conv of the plan: buffer names of its weight and bias (None: no bias), how it is applied, and (float16 3x3
    convs) the buffer names of the weight and bias of the Triton kernel."""
    w: str
    b: str | None
    stride: int
    pad: int
    relu: bool
    transpose: bool = False
    tw: str | None = None
    tb: str | None = None

    def __call__(self, fw, x, res=None):
        """conv(x) + bias, then ReLU if the conv has one, then + res."""
        if self.tw is not None and fw.triton and TC.usable(x, getattr(fw, self.tw).shape[1]):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, self.relu)
        w = getattr(fw, self.w)
        b = getattr(fw, self.b) if self.b else None
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad)
        y = F.relu(y) if self.relu else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one MIMOUNet in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=32):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
        b = self._basic
        self.stem = [b(m) for m in net.feat_extract]
        self.enc = [self._stack(e) for e in net.Encoder]
        self.dec = [self._stack(d) for d in net.Decoder]
        self.scm = [([b(m) for m in s.main], b(s.conv)) for s in (net.SCM2, net.SCM1)]
        self.fam = [b(f.merge) for f in (net.FAM2, net.FAM1)]
        self.convs = [b(m) for m in net.Convs]
        c = net.feat_extract[0].main[0].out_channels
        self.aff = [(self._split(a.conv[0], (c, 2 * c, 4 * c)), b(a.conv[1])) for a in net.AFFs]

    def _t(self, x, dtype=None, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x, persistent=False)
        return name

    def _basic(self, m):
        conv, relu = m.main[0], len(m.main) > 1
        tr = isinstance(conv, nn.ConvTranspose2d)
        tw = tb = None
        ci, co = conv.in_channels, conv.out_channels
        if (self.triton and not tr and conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
                and conv.bias is not None and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0
                and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(conv.weight), torch.float16, fmt=False)
            tb = self._t(conv.bias, torch.float32)
        return Conv(self._t(conv.weight), self._t(conv.bias) if conv.bias is not None else None, conv.stride[0],
                    conv.padding[0], relu, tr, tw, tb)

    def _stack(self, blk):
        return [(self._basic(r.main[0]), self._basic(r.main[1])) for r in blk.layers]

    def _split(self, m, sizes):
        """The 1x1 conv (with ReLU) of an AFF over [x1, x2, x4] -> one conv per input; the bias goes with the first;
        the ReLU is applied after the sum (forward() below)."""
        conv, out, s = m.main[0], [], 0
        for i, n in enumerate(sizes):
            bias = self._t(conv.bias) if i == 0 and conv.bias is not None else None
            out.append(Conv(self._t(conv.weight[:, s:s + n]), bias, 1, 0, False))
            s += n
        return out


def _up(x, f):
    return F.interpolate(x, scale_factor=f)            # nearest, as the authors


def _stack(fw, ops, x):
    for c1, c2 in ops:
        x = c2(fw, c1(fw, x), res=x)
    return x


def _scm(fw, ops, x):
    main, conv = ops
    y = x
    for c in main:
        y = c(fw, y)
    return conv(fw, torch.cat([x, y], 1))


def forward(net, fw, x):
    """x: [B, 3, H, W] padded to a multiple of 4, in the network's range, float32 -> the full-resolution output
    (float32 when the input is: the last residual is added to the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    x_2 = xh[..., ::2, ::2]                            # F.interpolate(x, scale_factor=0.5), nearest: every 2nd pixel
    x_4 = x_2[..., ::2, ::2]
    z2, z4 = _scm(fw, fw.scm[0], x_2), _scm(fw, fw.scm[1], x_4)
    st = fw.stem
    res1 = _stack(fw, fw.enc[0], st[0](fw, xh))
    t = st[1](fw, res1)
    res2 = _stack(fw, fw.enc[1], fw.fam[0](fw, t * z2, res=t))
    t = st[2](fw, res2)
    z = _stack(fw, fw.enc[2], fw.fam[1](fw, t * z4, res=t))
    (a1, b1, c1), o1 = fw.aff[0]
    (a2, b2, c2), o2 = fw.aff[1]
    zc1, zc2 = c1(fw, z), c2(fw, z)                    # the 1/4-scale parts of both AFFs, at 1/4
    f2 = o2(fw, F.relu(a2(fw, res1[..., ::2, ::2]) + b2(fw, res2) + _up(zc2, 2)))
    f1 = o1(fw, F.relu(a1(fw, res1) + _up(b1(fw, res2), 2) + _up(zc1, 4)))
    z = _stack(fw, fw.dec[0], z)
    z = _stack(fw, fw.dec[1], fw.convs[0](fw, torch.cat([st[3](fw, z), f2], 1)))
    z = _stack(fw, fw.dec[2], fw.convs[1](fw, torch.cat([st[4](fw, z), f1], 1)))
    return st[5](fw, z) + x
