"""The inference path of dbisf-PSS-NSC (PSSNSC(fast=True)): the network of dbis with the same weights, computed with
fewer and cheaper kernels.

- Weights: copies in the compute precision (float16 under autocast, else float32), in channels_last, made once per
  device and precision as non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis
  and the forward has no weight casts.
- Stride-1 3x3 convs: TF 'SAME' padding of a 3x3 stride-1 conv is one zero row / column on every side, i.e. the conv's
  own padding=1 (exact), so the separate F.pad copy of every conv is gone. Stride-2 convs keep the TF padding.
- A DenseBlock (nested skips) is a chain of four residual blocks: d2 gets x + n1, d3 gets (x + n1) + n2, ... and the
  output is (((x + n1) + n2) + n3) + n4, the same sums in the same order. So every ResBlock is conv -> ReLU -> conv
  + residual, and in float16 the stride-1 3x3 convs up to `triton_max_c` channels (default 128: all of them) run in our
  Triton kernel (triton_conv.py) with the bias, the ReLU and the residual add in the conv's epilogue (two kernels per
  ResBlock instead of four; the sums are accumulated in float32 and rounded to float16 once). At 1280x720 the kernel
  is faster than cuDNN plus its epilogue at all three widths (32 ch 0.50 vs 1.39 ms, 64 ch 0.34 vs 0.65, 128 ch 0.28 vs
  0.41, batch of 3 gray images, sweep_conv.py). Other convs (2 -> 32 input, 32 -> 1 output, stride 2, deconvs) go
  to cuDNN and torch.compile fuses their epilogue.
- The deconvs' ReLU and skip add are the epilogue of the deconv call (one fused pointwise kernel under compile).
- The gray images (blur, pred) and the TF bilinear pyramid stay float32, as under the authors' autocast; the last
  residual adds the float16 conv output to the float32 blur.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC
from .tfops import tf_same_pad


class Op:
    """One conv of the plan: buffer names of its weight and bias, its kind, and (float16 3x3 stride-1 convs that the
    Triton kernel takes) the buffer names of the kernel's weight and bias."""

    def __init__(self, w, b, kind, tw=None, tb=None):
        self.w, self.b, self.kind, self.tw, self.tb = w, b, kind, tw, tb

    def __call__(self, fw, x, res=None, relu=False):
        """conv(x) + bias, then ReLU if relu, then + res."""
        if self.tw is not None and TC.usable(x, getattr(fw, self.tw).shape[1]):
            return TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), res, relu)
        w, b = getattr(fw, self.w), getattr(fw, self.b)
        if self.kind == "t":
            y = F.conv_transpose2d(x, w, b, 2, 1)
        elif self.kind == "s2":
            y = F.conv2d(tf_same_pad(x, 3, 2), w, b, 2, 0)
        else:
            y = F.conv2d(x, w, b, 1, 1)
        y = F.relu(y) if relu else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one PSSNSC in one precision and layout, and the plan of convs (self.ops[name]) that uses them."""

    def __init__(self, net, dtype, channels_last=True, triton=True, triton_max_c=128):
        super().__init__()
        self._fmt = torch.channels_last if channels_last else torch.contiguous_format
        self._dtype, self._k = dtype, 0
        self.triton = triton and TC.AVAILABLE and dtype == torch.float16 and channels_last
        self.ops = {}
        for name, m in net.named_modules():
            if name.startswith("fast_") or not isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                continue
            if isinstance(m, nn.ConvTranspose2d):
                assert m.kernel_size == (4, 4) and m.stride == (2, 2) and m.padding == (1, 1)
                kind = "t"
            else:
                assert m.kernel_size == (3, 3) and m.padding == (0, 0)
                kind = "s2" if m.stride == (2, 2) else "s1"
            tw = tb = None
            ci, co = m.in_channels, m.out_channels
            if (self.triton and kind == "s1" and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0
                    and max(ci, co) <= triton_max_c):
                tw = self._t(TC.weight(m.weight), torch.float16, fmt=False)
                tb = self._t(m.bias, torch.float32)
            self.ops[name] = Op(self._t(m.weight), self._t(m.bias), kind, tw, tb)

    def _t(self, x, dtype=None, fmt=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and fmt:
            x = x.contiguous(memory_format=self._fmt)
        self.register_buffer(name, x, persistent=False)
        return name

    def __call__(self, name, x, res=None, relu=False):
        return self.ops[name](self, x, res, relu)


def _dense(fw, name, s):
    for k in (1, 2, 3, 4):
        p = f"db.{name}.d{k}."
        s = fw(p + "conv2", fw(p + "conv1", s, relu=True), res=s)
    return s


def _level(fw, i, blur, pred):
    """One level of the pyramid on gray images blur, pred (float32 [N, 1, h, w]) -> pred of this level, float32."""
    p = f"lv.{i}."
    t = torch.cat([blur, pred], 1).to(fw._dtype).contiguous(memory_format=fw._fmt)
    c13 = _dense(fw, "enc1_2", _dense(fw, "enc1_2", fw(p + "enc1_1", t, relu=True)))
    c23 = _dense(fw, "enc2_2", _dense(fw, "enc2_2", fw(p + "enc2_1", c13, relu=True)))
    c33 = _dense(fw, "enc3_2", _dense(fw, "enc3_2", fw(p + "enc3_1", c23, relu=True)))
    d31 = _dense(fw, "dec3_2", _dense(fw, "dec3_2", c33))
    d21 = _dense(fw, "dec2_2", _dense(fw, "dec2_2", fw(p + "dec2_3", d31, res=c23, relu=True)))
    d11 = _dense(fw, "dec1_2", _dense(fw, "dec1_2", fw(p + "dec1_3", d21, res=c13, relu=True)))
    return fw(p + "dec1_0", d11).float() + blur


def gray_forward(net, fw, x):
    """x [N, 1, H, W] float32, H and W multiples of 16 -> the finest prediction, float32."""
    pred = x
    for i in range(net.n_levels):
        blur, pred = net._level(i, x, pred)
        pred = _level(fw, i, blur, pred)
    return pred
