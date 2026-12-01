"""The inference path of dbisf-F-MIMO* (FMIMOUNet(fast=True)): the network of dbis with the same weights, computed
with fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), NCHW (DBISF_CL=1: channels_last,
  slower here because the FFTs want NCHW), made once per device and precision as non-persistent buffers of a submodule
  (FastWeights): the state dict stays the one of dbis and the forward has no weight casts.
- Res-FFT-ReLU block, FFT branch: one torch custom op (fftmix.py, opaque to torch.compile, which fuses everything
  around it: casts, the conv branch's adds, the residual): float32 rfft2, both complex channel matmuls and the complex
  ReLU in one Triton kernel on tensor cores (float16 operands, float32 accumulation) reading cuFFT's interleaved
  output directly, float32 irfft2. The 1/N of the authors' "backward" inverse is applied to the spectrum as the kernel
  loads it (the branch is positively homogeneous: the same function), which keeps the float16 operands in range.
- AFF: its 1x1 conv over [x1, up(x2), up(x4)] is split by input and applied at each input's own scale before the
  nearest upsampling (both linear, nearest upsampling copies values: the same function); the 1/1 input of the
  1/2-scale AFF is subsampled (the authors' nearest 0.5x) before its conv. Nearest 0.5x of the input as strided slices.
- Tiled rows: the authors' 256/32 grid, all tiles of a frame in one batch, and their linear blend computed as one row
  ramp and one column ramp per tile (the same products as their in-place multiplications).
- The final residual is added to the float32 input.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fftmix import fft_branch


# ------------------------------------------------------------------------------------------------ weights and plan
class Conv:
    """One conv of the plan: buffer name of its weight (no conv of FMIMO-UNet has a bias), how it is applied."""

    def __init__(self, w, stride, pad, relu, transpose=False):
        self.w, self.stride, self.pad, self.relu, self.transpose = w, stride, pad, relu, transpose

    def __call__(self, fw, x, res=None):
        w = getattr(fw, self.w)
        y = (F.conv_transpose2d(x, w, None, self.stride, self.pad) if self.transpose
             else F.conv2d(x, w, None, self.stride, self.pad))
        y = F.relu(y) if self.relu else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one FMIMOUNet in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, channels_last=None):
        super().__init__()
        if channels_last is None:
            channels_last = os.environ.get("DBISF_CL", "0") == "1"     # NCHW: the layout of the FFTs
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        b = self._basic
        self.stem = [b(m) for m in net.feat_extract]
        self.enc = [self._stack(e) for e in net.Encoder]
        self.dec = [self._stack(d) for d in net.Decoder]
        self.scm = [([b(m) for m in s.main], b(s.conv)) for s in (net.SCM2, net.SCM1)]
        self.fam = [b(f.merge) for f in (net.FAM2, net.FAM1)]
        self.convs = [b(m) for m in net.Convs]
        c = net.feat_extract[0].main[0].out_channels
        self.aff = [(self._split(a.conv[0], (c, 2 * c, 4 * c)), b(a.conv[1])) for a in net.AFFs]

    def _t(self, x, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x.contiguous() if x.dim() != 4 else x, persistent=False)
        return name

    def _wT(self, w):
        """A complex-weight part [Cin, Cout] -> float16 [Cout, Cin] (the operand layout of fftmix's kernel)."""
        name = f"t{self._k}"
        self._k += 1
        self.register_buffer(name, w.detach().t().to(torch.float16).contiguous(), persistent=False)
        return name

    def _basic(self, m):
        conv, relu = m.main[0], len(m.main) > 1
        assert conv.bias is None
        return Conv(self._t(conv.weight), conv.stride[0], conv.padding[0], relu, isinstance(conv, nn.ConvTranspose2d))

    def _stack(self, blk):
        out = []
        for r in blk.layers:
            f = r.main_fft
            out.append((Conv(self._t(r.main.conv1.weight), 1, 1, True), Conv(self._t(r.main.conv2.weight), 1, 1, False),
                        tuple(self._wT(t) for t in (f.complex_weight1_real, f.complex_weight1_imag,
                                                     f.complex_weight2_real, f.complex_weight2_imag))))
        return out

    def _split(self, m, sizes):
        """The 1x1 conv (with ReLU) of an AFF over [x1, x2, x4] -> one conv per input; the ReLU after the sum."""
        conv, out, s = m.main[0], [], 0
        for n in sizes:
            out.append(Conv(self._t(conv.weight[:, s:s + n]), 1, 0, False))
            s += n
        return out


# ------------------------------------------------------------------------------------------------ forward
def _up(x, f):
    return F.interpolate(x, scale_factor=f)            # nearest, as the authors


def _stack(fw, ops, x):
    for c1, c2, ws in ops:
        f = fft_branch(x.float().contiguous(), *(getattr(fw, n) for n in ws))
        x = c2(fw, c1(fw, x), res=x) + f.to(x.dtype)
    return x


def _scm(fw, ops, x):
    main, conv = ops
    y = x
    for c in main:
        y = c(fw, y)
    return conv(fw, torch.cat([x, y], 1))


def net_forward(fw, x):
    """x: [B, 3, H, W] padded to a multiple of 4, float32 in [0, 1] -> the full-resolution output, float32."""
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
    return st[5](fw, z).float() + x


# ------------------------------------------------------------------------------------------------ tiles
def grid_plan(h, w, k, overlap):
    """The authors' grid (blocks/grids.py) as tile corners and, per tile, its row and column blend ramps."""
    k1, k2 = min(h, k), min(w, k)
    s1, s2 = k1 - overlap, k2 - overlap
    nr = (h - overlap - 1) // s1 + 1
    nc = (w - overlap - 1) // s2 + 1
    step_j = k2 if nc == 1 else s2
    step_i = k1 if nr == 1 else s1
    idx = []
    i, last_i = 0, False
    while i < h and not last_i:
        j = 0
        if i + k1 >= h:
            i, last_i = h - k1, True
        last_j = False
        while j < w and not last_j:
            if j + k2 >= w:
                j, last_j = w - k2, True
            idx.append((i, j))
            j += step_j
        i += step_i
    ek1, ek2, ov = nr * s1 + overlap * 2 - h, nc * s2 + overlap * 2 - w, overlap

    def ramp(n, a, b):
        return [a + (b - a) * t / (n - 1) for t in range(n)] if n > 1 else [a] * n

    rows, cols = [], []
    for i, j in idx:
        r, c = [1.0] * k1, [1.0] * k2
        for cond, sl, vals, v in (
                (i != 0 and i + k1 != h, slice(0, ov), ramp(ov, 0., 1.), r),
                (i + k1 * 2 - ek1 < h, slice(k1 - ov, k1), ramp(ov, 1., 0.), r),
                (i + k1 == h, slice(0, ek1), ramp(ek1, 0., 1.), r),
                (i + k1 * 2 - ek1 == h, slice(k1 - ek1, k1), ramp(ek1, 1., 0.), r),
                (j != 0 and j + k2 != w, slice(0, ov), ramp(ov, 0., 1.), c),
                (j + k2 * 2 - ek2 < w, slice(k2 - ov, k2), ramp(ov, 1., 0.), c),
                (j + k2 == w, slice(0, ek2), ramp(ek2, 0., 1.), c),
                (j + k2 * 2 - ek2 == w, slice(k2 - ek2, k2), ramp(ek2, 1., 0.), c)):
            if cond:
                for t, q in zip(range(*sl.indices(len(v))), vals):
                    v[t] *= q
        rows.append(r)
        cols.append(c)
    return idx, k1, k2, rows, cols


_PLANS = {}


def tiled_forward(fw, x, k, overlap, net=net_forward):
    """x [1, 3, H, W] float32 -> the authors' tiled output: tiles of k x k in one batch, linear blend."""
    h, w = x.shape[-2:]
    key = (h, w, k, overlap, x.device)
    if key not in _PLANS:
        idx, k1, k2, rows, cols = grid_plan(h, w, k, overlap)
        _PLANS[key] = (idx, k1, k2, torch.tensor(rows, device=x.device).view(-1, 1, k1, 1),
                       torch.tensor(cols, device=x.device).view(-1, 1, 1, k2))
    idx, k1, k2, rr, cc = _PLANS[key]
    parts = torch.cat([x[:, :, i:i + k1, j:j + k2] for i, j in idx])
    outs = net(fw, parts) * rr * cc
    preds = x.new_zeros(x.shape)
    for n, (i, j) in enumerate(idx):
        preds[:, :, i:i + k1, j:j + k2] += outs[n:n + 1]
    return preds
