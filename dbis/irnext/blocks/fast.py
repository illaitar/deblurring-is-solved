"""The inference path of dbisf-IRNeXt* (IRNeXt(fast=True)): the network of dbis with the same weights, computed with
fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis and the
  forward has no weight casts.
- Dynamic filter (deeppool.py): its filter is pooled to 1x1 before it is made, so it is the same 3x3 filter at every
  pixel: the unfold (a 9x copy of the map) becomes a depthwise 3x3 conv of the reflect-padded map. Its BatchNorm is
  folded into the 1x1 conv that makes the filter, and its per-channel scales lamb_l * (inside_all + 1) into the
  depthwise weights: out = dw(x) - lamb_l * inside_all * mean(x) + (lamb_h + 1) * x (exact algebra). The filter
  (1x1 conv, tanh) in float32; the window mean as two products with banded averaging matrices (window_mean below).
- SCM's InstanceNorm in float32 statistics; nearest 0.5x input pyramid as strided slices (the same values).
- float16: the 3x3 convs at 32 and 64 channels (full and half resolution: ResBlocks, FAM) in our Triton kernel
  (triton_conv.py) with bias, GELU and residual add in the epilogue, so a ResBlock is two kernels. At 1280x736 the
  kernel takes 175-217 us at 32 channels against 330 us for cuDNN's conv alone (+75-110 us for the separate GELU or
  residual kernel), 135-153 us at 64 channels (cuDNN 223-239 with the epilogue). The 128-channel convs (1/4) stay
  cuDNN: the kernel's autotuning takes ~10 minutes there.
- The authors' coarse outputs (ConvsOut at 1/4 and 1/2, training loss only) are not computed.
- The final residual is added to the float32 input, as under the authors' autocast.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC
from .deeppool import TRAIN_SIZE


class Conv:
    """One conv of the plan: buffer names of its weight and bias, how it is applied, and (float16 3x3 convs at 32
    channels) the names of the weight and bias of the Triton kernel."""

    __slots__ = ("w", "b", "stride", "pad", "gelu", "transpose", "tw", "tb")

    def __init__(self, w, b, stride, pad, gelu, transpose=False, tw=None, tb=None):
        self.w, self.b, self.stride, self.pad, self.gelu = w, b, stride, pad, gelu
        self.transpose, self.tw, self.tb = transpose, tw, tb

    def __call__(self, fw, x, res=None):
        """conv(x) + bias, then GELU if the conv has one, then + res."""
        if self.tw is not None and fw.triton and TC.usable(x, getattr(fw, self.tw).shape[1]):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, self.gelu)
        w = getattr(fw, self.w)
        b = getattr(fw, self.b) if self.b else None
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad)
        y = F.gelu(y) if self.gelu else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one IRNeXt in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=64):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = bool(triton) and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
        b = self._basic
        self.stem = [b(m) for m in net.feat_extract]
        self.enc = [self._stage(s) for s in net.Encoder]
        self.dec = [self._stage(s) for s in net.Decoder]
        self.scm = [self._scm(s) for s in (net.SCM2, net.SCM1)]
        self.fam = [b(f.merge) for f in (net.FAM2, net.FAM1)]
        self.convs = [b(m) for m in net.Convs]

    def _t(self, x, dtype=None, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x.contiguous() if x.dim() != 4 else x, persistent=False)
        return name

    def _basic(self, m):
        conv, gelu = m.main[0], len(m.main) > 1
        tr = isinstance(conv, nn.ConvTranspose2d)
        tw = tb = None
        ci, co = conv.in_channels, conv.out_channels
        if (self.triton and not tr and conv.kernel_size == (3, 3) and conv.stride == (1, 1) and conv.padding == (1, 1)
                and conv.bias is not None and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0
                and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(conv.weight), torch.float16, fmt=False)
            tb = self._t(conv.bias, torch.float32)
        return Conv(self._t(conv.weight), self._t(conv.bias) if conv.bias is not None else None, conv.stride[0],
                    conv.padding[0], gelu, tr, tw, tb)

    def _dyn(self, d):
        """dynamic_filter -> (1x1 conv weight [g*9, C] and bias with the BatchNorm folded, float32; per-channel
        a = lamb_l (inside_all + 1), m = lamb_l inside_all, h = lamb_h + 1, float32)."""
        bn = d.bn
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w = d.conv.weight[:, :, 0, 0] * s[:, None]
        bias = bn.bias - bn.running_mean * s
        ins = d.inside_all.reshape(-1)
        a = d.lamb_l * (ins + 1.0)
        m = d.lamb_l * ins
        h = d.lamb_h + 1.0
        f32 = torch.float32
        return (self._t(w, f32), self._t(bias, f32), self._t(a, f32), self._t(m, f32), self._t(h, f32),
                d.group, d.kernel_size)

    def _pool(self, p):
        return ([self._t(c.weight) for c in p.convs], [self._dyn(d) for d in p.dynas], list(p.pools_sizes),
                self._t(p.conv_sum.weight))

    def _stage(self, st):
        out = []
        for r in st.layers:
            mid = r.main[1]
            out.append((self._basic(r.main[0]), self._pool(mid) if not isinstance(mid, nn.Identity) else None,
                        self._basic(r.main[2])))
        return out

    def _scm(self, s):
        convs = [self._basic(m) for m in s.main[:4]]
        inn = s.main[4]
        return convs, self._t(inn.weight, torch.float32), self._t(inn.bias, torch.float32), inn.eps


def _box(n, k, device, dtype):
    """[n, n] matrix B with (v @ B)[j] = the mean of v over the window of k samples that output j of the authors' box
    mean takes (deeppool.window_mean: the valid windows, then replicate padding back to n)."""
    nv = n - k + 1
    j = torch.arange(n, device=device)
    start = (j - (n - nv) // 2).clamp(0, nv - 1)
    i = torch.arange(n, device=device)[:, None]
    return (((i >= start[None, :]) & (i < start[None, :] + k)).to(torch.float32) / k).to(dtype)


def window_mean(x, base=120):
    """deeppool.window_mean as two matrix products (rows, then columns) instead of cumulative sums: inductor's split
    cumsum kernel fails with an illegal memory access under CUDA graphs. Float16 products accumulate in float32."""
    _, _, h, w = x.shape
    k1, k2 = min(h, h * base // TRAIN_SIZE), min(w, w * base // TRAIN_SIZE)
    return torch.matmul(_box(h, k1, x.device, x.dtype).t(), torch.matmul(x, _box(w, k2, x.device, x.dtype)))


def _dynamic(fw, op, x):
    """dynamic_filter of the dbis network on x [N, C, h, w] (compute dtype)."""
    wn, bn, an, mn, hn, g, k = op
    n, c, h, w = x.shape
    xf = x.float()
    low = torch.tanh(F.linear(xf.mean(dim=(2, 3)), getattr(fw, wn), getattr(fw, bn)))      # [N, g*9]
    a = getattr(fw, an)
    filt = low.view(n, g, 1, k * k).expand(n, g, c // g, k * k).reshape(n, c, k * k) * a[None, :, None]
    xp = F.pad(x, (k // 2,) * 4, mode="reflect")
    dw = F.conv2d(xp.reshape(1, n * c, h + k - 1, w + k - 1), filt.reshape(n * c, 1, k, k).to(x.dtype),
                  groups=n * c).view(n, c, h, w)
    out = dw.float() - getattr(fw, mn)[None, :, None, None] * window_mean(x).float() \
        + getattr(fw, hn)[None, :, None, None] * xf
    return out.to(x.dtype)


def _deeppool(fw, op, x):
    convs, dyns, sizes, wsum = op
    size = x.shape[2:]
    resl = x
    y_up = None
    for i, s in enumerate(sizes):
        p = F.avg_pool2d(x, s, s)
        y = _dynamic(fw, dyns[i], F.conv2d(p if i == 0 else p + y_up, getattr(fw, convs[i]), None, 1, 1))
        resl = resl + F.interpolate(y, size, mode="bilinear", align_corners=True)
        if i != len(sizes) - 1:
            y_up = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=True)
    return F.conv2d(F.gelu(resl), getattr(fw, wsum), None, 1, 1)


def _stage(fw, ops, x):
    for c1, pool, c2 in ops:
        t = c1(fw, x)
        if pool is not None:
            t = _deeppool(fw, pool, t)
        x = c2(fw, t, res=x)
    return x


def _scm(fw, op, x):
    convs, wn, bn, eps = op
    for c in convs:
        x = c(fw, x)
    return F.instance_norm(x.float(), weight=getattr(fw, wn), bias=getattr(fw, bn), eps=eps).to(fw._dtype)


def forward(net, fw, x):
    """x: [B, 3, H, W] padded to a multiple of 32, float32 -> the full-resolution output (float32: the last residual
    is added to the float32 input)."""
    xh = x.to(fw._dtype).contiguous(memory_format=fw._fmt)
    x_2 = xh[..., ::2, ::2]                            # F.interpolate(x, scale_factor=0.5), nearest: every 2nd pixel
    x_4 = x_2[..., ::2, ::2]
    z2, z4 = _scm(fw, fw.scm[0], x_2), _scm(fw, fw.scm[1], x_4)
    st = fw.stem
    res1 = _stage(fw, fw.enc[0], st[0](fw, xh))
    res2 = _stage(fw, fw.enc[1], fw.fam[0](fw, torch.cat([st[1](fw, res1), z2], 1)))
    z = _stage(fw, fw.enc[2], fw.fam[1](fw, torch.cat([st[2](fw, res2), z4], 1)))
    z = _stage(fw, fw.dec[0], z)
    z = _stage(fw, fw.dec[1], fw.convs[0](fw, torch.cat([st[3](fw, z), res2], 1)))
    z = _stage(fw, fw.dec[2], fw.convs[1](fw, torch.cat([st[4](fw, z), res1], 1)))
    return st[5](fw, z).float() + x
