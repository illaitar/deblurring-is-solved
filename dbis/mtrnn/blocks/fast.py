"""The inference path of dbisf-MT-RNN (MTRNN(fast=True)): the network of dbis with the same weights, computed with
fewer and cheaper kernels, in float16 at full resolution and bfloat16 at 1/2 and 1/4.

- Range: the authors run the network on 0..255 images. Its 1/2 and 1/4 scales have a huge dynamic range: on some
  frames (RealBlur-J scene015 / scene071) the bottleneck reaches 5e8 in those units, while the full-resolution layers
  stay below 1.2e5 (diag_fp16.py). float16 (max 65504) overflows there in any units (the benchmark's fp16 check of the
  authors' code: 5.5 dB). So the full-resolution layers run in float16 and the 1/2 and 1/4 scales (conv2_c .. conv5_*,
  conv6_1, conv6_c) in bfloat16, which has the range of float32 and the tensor-core speed of float16 (`mid`; float32
  possible, with TF32 convs).
- Units: the network is convs, LeakyReLU, residual adds and concatenations only, so it is positively homogeneous once
  the biases scale with it: f(x / 255; biases / 255) = f(x; biases) / 255 exactly. All biases are divided by 255 once
  (`scale`) and the network runs on [0, 1] images: the full-resolution activations stay far inside float16.
- Mean shifts: sub_mean and add_mean are 1x1 convs with identity weights and opposite biases (checked when the weights
  are made), so sub_mean(add_mean(z)) between two passes is z: the estimate is carried mean-shifted and add_mean is
  applied once, to the last estimate, in float32. x_in = sub_mean(input) is computed once, in float32.
- First pass: its recurrent features are its own (cat([c, c])), so conv2_c and conv3_c of that pass use the 1x1 weight
  with its two input halves summed (the same linear map on half the channels).
- Weights: copies in the compute precision of their layer, in channels_last, made once per device and precision as
  non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis and the forward has no
  weight casts. The forward runs with autocast off (its dtypes are explicit).
- Upsampling conv6_1 (conv5_1 optional): the transposed conv 4x4 / 2 as a 3x3 conv with 4 x the outputs at the coarse
  resolution and a pixel shuffle (_subpixel; the same function, cuDNN runs it about 2x faster).
- float16: the 3x3 convs of the ResnetBlocks at full resolution (32 channels) run in our Triton kernel
  (triton_conv.py) with bias, LeakyReLU and the residual add in the epilogue: a ResnetBlock is two kernels.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC

SCALE = 1.0 / 255.0


@dataclass(frozen=True)
class Conv:
    """One conv of the plan: buffer names of its weight and bias, how it is applied, act (0 none, 2 LeakyReLU(0.1))
    and, for float16 3x3 convs, the buffer names of the weight and bias of the Triton kernel."""
    w: str
    b: str
    stride: int
    pad: int
    act: int
    transpose: bool = False
    tw: str | None = None
    tb: str | None = None

    def __call__(self, fw, x, res=None):
        """act(conv(x) + bias), then + res."""
        if self.tw is not None and fw.triton and TC.usable(x, getattr(fw, self.tw).shape[1]):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, self.act)
        w, b = getattr(fw, self.w), getattr(fw, self.b)
        if self.transpose:
            y = F.conv_transpose2d(x, w, b, self.stride, self.pad)
        else:
            y = F.conv2d(x, w, b, self.stride, self.pad)
        y = F.leaky_relu(y, 0.1) if self.act == 2 else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one MTRNN, full resolution in `dtype` and the 1/2 and 1/4 scales in `mid` (float32 when dtype is
    float32), biases x `scale`, in one layout, and the plan that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=32, subpixel=(False, True),
                 scale=SCALE, mid=torch.bfloat16):
        super().__init__()
        self.scale, self.gain = float(scale), float(scale) * 255.0     # biases x scale, images x gain (0..255 x scale)
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self._mid = torch.float32 if dtype == torch.float32 else mid
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self._tmax = triton_max_c
        sw, sb = net.sub_mean.weight.detach().flatten(1), net.sub_mean.bias.detach()
        aw, ab = net.add_mean.weight.detach().flatten(1), net.add_mean.bias.detach()
        eye = torch.eye(3, device=sw.device)
        if not (torch.equal(sw, eye) and torch.equal(aw, eye) and torch.equal(sb, -ab)):
            raise ValueError("dbisf-MT-RNN needs identity mean-shift weights with opposite biases")
        self.register_buffer("mean", (ab.float() * self.scale).view(1, 3, 1, 1), persistent=False)
        self.iters = net.iters
        hi, md = dtype, self._mid
        b, rb = self._basic, self._rb
        self.c1 = (b(net.conv1_1, hi), [rb(m, hi) for m in (net.conv1_2, net.conv1_3, net.conv1_4)])
        self.c2 = (b(net.conv2_1, hi), b(net.conv2_c, md), self._halves(net.conv2_c, md),
                   [rb(m, md) for m in (net.conv2_2, net.conv2_3, net.conv2_4)])
        self.c3 = (b(net.conv3_1, md), b(net.conv3_c, md), self._halves(net.conv3_c, md),
                   [rb(m, md) for m in (net.conv3_2, net.conv3_3, net.conv3_4)])
        self.c4 = [rb(m, md) for m in (net.conv4_1, net.conv4_2, net.conv4_3)]
        self.sub = tuple(subpixel)
        up = lambda m, s: self._subpixel(m, md) if s else b(m, md)  # noqa: E731
        self.c5 = (up(net.conv5_1, self.sub[0]), b(net.conv5_c, md),
                   [rb(m, md) for m in (net.conv5_2, net.conv5_3, net.conv5_4)])
        self.c6 = (up(net.conv6_1, self.sub[1]), b(net.conv6_c, md),
                   [rb(m, hi) for m in (net.conv6_2, net.conv6_3, net.conv6_4)])
        self.prd = b(net.img_prd, hi)

    def _t(self, x, dtype, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x, persistent=False)
        return name

    def _conv(self, conv, act, dtype, weight=None):
        tr = isinstance(conv, nn.ConvTranspose2d)
        w = conv.weight if weight is None else weight
        bias = conv.bias.detach().float() * self.scale
        tw = tb = None
        ci, co = w.shape[1], w.shape[0]
        if (self.triton and dtype == torch.float16 and not tr and tuple(w.shape[2:]) == (3, 3)
                and conv.stride == (1, 1) and conv.padding == (1, 1) and ci % 16 == 0 and co % 16 == 0
                and co & (co - 1) == 0 and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(w), torch.float16, fmt=False)
            tb = self._t(bias, torch.float32)
        return Conv(self._t(w, dtype), self._t(bias, dtype), conv.stride[0], conv.padding[0], act, tr, tw, tb)

    def _basic(self, seq, dtype):
        """nn.Sequential(conv[, LeakyReLU(0.1)]) of layers.py."""
        return self._conv(seq[0], 2 if len(seq) > 1 else 0, dtype)

    def _rb(self, m, dtype):
        return self._conv(m.stem[0], 2, dtype), self._conv(m.stem[2], 0, dtype)

    def _subpixel(self, seq, dtype):
        """upconv (ConvTranspose2d(4, 2, 1) + LeakyReLU) -> a 3x3 conv with 4 * Cout outputs at the input resolution,
        then pixel_shuffle(2) (forward()): output (2i + a, 2j + b) takes input rows i - 1, i (a = 0, taps 3, 1) or i,
        i + 1 (a = 1, taps 2, 0), columns alike; the other taps of the 3x3 kernel are zero. Exact (zero padding at the
        border is the transposed conv's cropping); the LeakyReLU commutes with the shuffle."""
        t = seq[0]
        wt = t.weight.detach()                                  # [Cin, Cout, 4, 4]
        ci, co = wt.shape[:2]
        w3 = wt.new_zeros(co, 2, 2, ci, 3, 3)                   # [c, a, b, ci, dy, dx] -> channel c * 4 + a * 2 + b
        taps = {0: {0: 3, 1: 1}, 1: {1: 2, 2: 0}}               # phase -> {3x3 row index (dy + 1): transposed-conv tap}
        for a, ra in taps.items():
            for bb, rb_ in taps.items():
                for dy, ky in ra.items():
                    for dx, kx in rb_.items():
                        w3[:, a, bb, :, dy, dx] = wt[:, :, ky, kx].t()
        w3 = w3.reshape(4 * co, ci, 3, 3)
        bias = t.bias.detach().float().repeat_interleave(4) * self.scale
        return Conv(self._t(w3, dtype), self._t(bias, dtype), 1, 1, 2)

    def _halves(self, seq, dtype):
        """The 1x1 conv over cat([c, f]) for f = c (first pass): one conv with the two input halves of its weight summed."""
        w = seq[0].weight.detach()
        c = w.shape[1] // 2
        return self._conv(seq[0], 0, dtype, weight=w[:, :c] + w[:, c:])


def _stack(fw, blocks, x):
    for c1, c2 in blocks:
        x = c2(fw, c1(fw, x), res=x)
    return x


def forward(net, fw, x):
    """x: [B, 3, H, W] (H, W multiples of 4) float32 in [0, 1] -> the last estimate in [0, 1] (float32)."""
    with torch.autocast(x.device.type, enabled=False):
        return _forward(fw, x)


def _forward(fw, x):
    md = fw._mid
    x_in32 = x * fw.gain - fw.mean                             # sub_mean(255 x) x scale
    xh = x_in32.to(fw._dtype).contiguous(memory_format=fw._fmt)
    z, f1, f2 = xh, None, None                                 # first pass: x_d = sub_mean(input) = x_in
    out = None
    for i in range(fw.iters):
        a, blocks = fw.c1
        c1 = _stack(fw, blocks, a(fw, torch.cat([xh, z], 1)))
        down, cat_c, half_c, blocks = fw.c2
        c2 = down(fw, c1).to(md)
        c2 = _stack(fw, blocks, half_c(fw, c2) if f1 is None else cat_c(fw, torch.cat([c2, f1], 1)))
        down, cat_c, half_c, blocks = fw.c3
        c3 = down(fw, c2)
        c3 = _stack(fw, blocks, half_c(fw, c3) if f2 is None else cat_c(fw, torch.cat([c3, f2], 1)))
        c4 = _stack(fw, fw.c4, c3)
        up, cc, blocks = fw.c5
        u = F.pixel_shuffle(up(fw, c4), 2) if fw.sub[0] else up(fw, c4)
        c5 = _stack(fw, blocks, cc(fw, torch.cat([u, c2], 1)))
        up, cc, blocks = fw.c6
        u = F.pixel_shuffle(up(fw, c5), 2) if fw.sub[1] else up(fw, c5)
        c6 = _stack(fw, blocks, cc(fw, torch.cat([u, c1.to(md)], 1)).to(fw._dtype))
        if i == fw.iters - 1:
            out = (fw.prd(fw, c6).float() + x * fw.gain) / fw.gain  # add_mean(img_prd(c6) + x_in) / (255 scale)
        else:
            z = fw.prd(fw, c6, res=xh)                         # the mean-shifted estimate: sub_mean(add_mean(.)) = id
            f1, f2 = c5, c4
    return out
