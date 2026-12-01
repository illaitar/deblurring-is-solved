"""The inference path of dbisf-ConvIR-L (ConvIR(fast=True)): the network of dbis with the same weights, computed with
fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), in channels_last, made once per
  device and precision as non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis
  and the forward has no weight casts.
- float16: the 3x3 convs at 32 and 64 channels (full and half resolution: the ResBlocks of EBlock 1-2 and DBlock 2-3,
  the conv_sum of their DeepPoolLayer, FAM2) run in our Triton kernels (triton_conv.py) with the bias, the GELU and
  the residual add in the conv's epilogue, so a ResBlock is two kernels instead of four or more. At 128 channels cuDNN
  plus the epilogue torch.compile fuses stays (compiled 1280x720: Triton up to 32 channels 39.6 ms, up to 64 38.7,
  up to 128 40.8).
- The dynamic filters of DeepPoolLayer (dynamic_filter, spatial_strip_att, predicted from global means, so one filter
  per channel and image, not per pixel) as depthwise filters: the unfold of the authors (9 copies of the map) becomes 9
  (3) shifted slices of the reflect-padded map, summed with per-channel weights; the identity terms (lamb_h + 1, beta)
  go into the centre tap, the BatchNorm of the filter predictor into its 1x1 conv. The filter maths runs in float32,
  as under the authors' autocast (their lamb parameters promote it). The three average pools as a 2x2 chain.
- The SCM's InstanceNorm in float32. The authors' coarse outputs (ConvsOut at 1/4 and 1/2, used only by the
  multi-scale training loss) are not computed; the nearest 0.5x input pyramid as strided slices; the final residual is
  added to the float32 input, as under the authors' autocast.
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
    gelu: bool
    transpose: bool = False
    tw: str | None = None
    tb: str | None = None

    def __call__(self, fw, x, res=None):
        """conv(x) + bias, then GELU if the conv has one, then + res."""
        if self.tw is not None and fw.triton:
            tw = getattr(fw, self.tw)
            if TC.usable(x, tw.shape[1]):
                return TC.conv3x3(x, tw, getattr(fw, self.tb), res, self.gelu)
        w = getattr(fw, self.w)
        b = getattr(fw, self.b) if self.b else None
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad)
        y = F.gelu(y) if self.gelu else y
        return y if res is None else y + res


@dataclass(frozen=True)
class Dyn:
    """One MultiShapeKernel (square dynamic filter + cubic strip attention) at dilation d: buffer names of the folded
    float32 tensors. Per part P (sq, h, w): P_w [G * taps, C] (1x1 conv of the predictor, BN folded for sq), P_b (sq
    only), P_a = (inside_all + 1) * lamb_l, P_c = -inside_all * lamb_l (times the mean), P_e = lamb_h + 1 (centre tap);
    gamma, beta of the cubic attention."""
    d: int
    group: int
    names: tuple


class FastWeights(nn.Module):
    """The weights of one ConvIR in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=64):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
        b = self._basic
        self.stem = [b(m) for m in net.feat_extract]
        self.enc = [self._stack(e) for e in net.Encoder]
        self.dec = [self._stack(d) for d in net.Decoder]
        self.scm = [self._scm(s) for s in (net.SCM2, net.SCM1)]
        self.fam = [b(f.merge) for f in (net.FAM2, net.FAM1)]
        self.convs = [b(m) for m in net.Convs]

    def _t(self, x, dtype=None, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        else:
            x = x.contiguous()
        self.register_buffer(name, x, persistent=False)
        return name

    def _conv(self, conv, gelu):
        tr = isinstance(conv, nn.ConvTranspose2d)
        tw = tb = None
        ci, co = conv.in_channels, conv.out_channels
        if (self.triton and not tr and conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
                and conv.dilation == (1, 1) and conv.groups == 1 and ci % 16 == 0 and co % 16 == 0
                and co & (co - 1) == 0 and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(conv.weight), torch.float16, fmt=False)
            bias = conv.bias if conv.bias is not None else torch.zeros(co, device=conv.weight.device)
            tb = self._t(bias, torch.float32)
        return Conv(self._t(conv.weight), self._t(conv.bias) if conv.bias is not None else None, conv.stride[0],
                    conv.padding[0], gelu, tr, tw, tb)

    def _basic(self, m):
        return self._conv(m.main[0], len(m.main) > 1)

    def _f32(self, x):
        return self._t(x, torch.float32, fmt=False)

    def _dyn(self, msk):
        sq, cub = msk.square_att, msk.strip_att
        hs, ws = cub.H_spatial_att, cub.W_spatial_att
        bn = sq.bn
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        n = []
        n += [self._f32(sq.conv.weight[:, :, 0, 0] * s[:, None]), self._f32(bn.bias - bn.running_mean * s)]
        for part in (sq, hs, ws):
            ia = part.inside_all.reshape(-1)
            if part is not sq:
                n.append(self._f32(part.conv.weight[:, :, 0, 0]))
            n += [self._f32((ia + 1) * part.lamb_l), self._f32(-ia * part.lamb_l), self._f32(part.lamb_h + 1)]
        n += [self._f32(cub.gamma.reshape(-1)), self._f32(cub.beta.reshape(-1))]
        assert sq.group == hs.group == ws.group and sq.kernel_size == hs.k == ws.k == 3
        assert sq.dilation == hs.dilation == ws.dilation
        return Dyn(sq.dilation, sq.group, tuple(n))

    def _deeppool(self, dp):
        return ([self._conv(c, False) for c in dp.convs], [self._dyn(m) for m in dp.dynas],
                self._conv(dp.conv_sum, False))

    def _stack(self, blk):
        out = []
        for r in blk.layers:
            mid = r.main[1]
            out.append((self._basic(r.main[0]), None if isinstance(mid, nn.Identity) else self._deeppool(mid),
                        self._basic(r.main[2])))
        return out

    def _scm(self, s):
        convs = [self._basic(m) for m in s.main[:4]]
        inorm = s.main[4]
        return convs, (self._f32(inorm.weight), self._f32(inorm.bias), inorm.eps)


def _up(y, size):
    return F.interpolate(y, size=size, mode="bilinear", align_corners=True)


def _expand(f, group, c):
    """[n, G, taps] -> [n, C, taps] (channel c takes the filter of group c // (C / G))."""
    return f.repeat_interleave(c // group, dim=1)


def _multishape(fw, dy, x):
    """MultiShapeKernel of the authors on x float32 [n, C, h, w]: strip_att(x) + square_att(x)."""
    (w_sq, b_sq, a_sq, c_sq, e_sq, w_h, a_h, c_h, e_h, w_w, a_w, c_w, e_w, gamma, beta) = (
        getattr(fw, k) for k in dy.names)
    d, g = dy.d, dy.group
    n, c, h, w = x.shape
    m = x.mean((2, 3))                                                       # [n, C]
    # square: dilated 3x3 per channel, reflect padded; identity terms in the centre tap
    k_sq = _expand(torch.tanh((m[:, None, :] * w_sq).sum(-1) + b_sq).reshape(n, g, 9), g, c) * a_sq[None, :, None]
    k_sq[:, :, 4] += e_sq + beta
    xp = F.pad(x, (d, d, d, d), mode="reflect")
    out = (c_sq * m)[:, :, None, None]
    for ky in range(3):
        for kx in range(3):
            out = out + xp[:, :, ky * d:ky * d + h, kx * d:kx * d + w] * k_sq[:, :, ky * 3 + kx, None, None]
    # strip along W (H_spatial_att: kernel 1 x 3, reflect pad along W, mean per row)
    k_h = _expand(torch.tanh((m[:, None, :] * w_h).sum(-1)).reshape(n, g, 3), g, c) * a_h[None, :, None]
    k_h[:, :, 1] += e_h
    xr = xp[:, :, d:d + h, :]
    yh = (c_h[None, :, None, None] * x.mean(3, keepdim=True))
    for kx in range(3):
        yh = yh + xr[:, :, :, kx * d:kx * d + w] * k_h[:, :, kx, None, None]
    # strip along H (W_spatial_att on yh: kernel 3 x 1, reflect pad along H, mean per column)
    mh = yh.mean((2, 3))
    k_w = _expand(torch.tanh((mh[:, None, :] * w_w).sum(-1)).reshape(n, g, 3), g, c) * a_w[None, :, None]
    k_w[:, :, 1] += e_w
    yp = F.pad(yh, (0, 0, d, d), mode="reflect")
    yw = (c_w[None, :, None, None] * yh.mean(2, keepdim=True))
    for ky in range(3):
        yw = yw + yp[:, :, ky * d:ky * d + h, :] * k_w[:, :, ky, None, None]
    return out + gamma[None, :, None, None] * yw


def _deeppool(fw, ops, x):
    convs, dyns, conv_sum = ops
    size = x.shape[2:]
    p2 = F.avg_pool2d(x, 2)
    p4 = F.avg_pool2d(p2, 2)
    p8 = F.avg_pool2d(p4, 2)
    resl = x.float()
    y_up = None
    for i, p in enumerate((p8, p4, p2)):
        t = p if y_up is None else (p.float() + y_up).to(fw._dtype)
        y = _multishape(fw, dyns[i], convs[i](fw, t).float())
        resl = resl + _up(y, size)
        if i < 2:
            y_up = _up(y, (2 * y.shape[2], 2 * y.shape[3]))
    return conv_sum(fw, F.gelu(resl).to(fw._dtype).contiguous(memory_format=fw._fmt))


def _stack(fw, ops, x):
    for c1, dp, c2 in ops:
        t = c1(fw, x)
        if dp is not None:
            t = _deeppool(fw, dp, t)
        x = c2(fw, t, res=x)
    return x


def _scm(fw, ops, x):
    convs, (wn, bn, eps) = ops
    for c in convs:
        x = c(fw, x)
    y = F.instance_norm(x.float(), weight=getattr(fw, wn), bias=getattr(fw, bn), eps=eps)
    return y.to(fw._dtype)


def forward(net, fw, x):
    """x: [B, 3, H, W] padded to a multiple of 32, float32 -> the full-resolution output (float32: the last residual is
    added to the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    x_2 = xh[..., ::2, ::2]                            # F.interpolate(x, scale_factor=0.5), nearest: every 2nd pixel
    x_4 = x_2[..., ::2, ::2]
    z2, z4 = _scm(fw, fw.scm[0], x_2), _scm(fw, fw.scm[1], x_4)
    st = fw.stem
    res1 = _stack(fw, fw.enc[0], st[0](fw, xh))
    res2 = _stack(fw, fw.enc[1], fw.fam[0](fw, torch.cat([st[1](fw, res1), z2], 1)))
    z = _stack(fw, fw.enc[2], fw.fam[1](fw, torch.cat([st[2](fw, res2), z4], 1)))
    z = _stack(fw, fw.dec[0], z)
    z = _stack(fw, fw.dec[1], fw.convs[0](fw, torch.cat([st[3](fw, z), res2], 1)))
    z = _stack(fw, fw.dec[2], fw.convs[1](fw, torch.cat([st[4](fw, z), res1], 1)))
    return st[5](fw, z) + x
