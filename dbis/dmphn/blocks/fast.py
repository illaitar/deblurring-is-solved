"""The inference path of dbisf-DMPHN-1-2-4 (DMPHN(fast=True)): the network of dbis with the same weights, computed
with fewer and cheaper kernels.

- Patches as a batch: the authors run the level-3 encoder four times (one call per quarter of the frame), the level-3
  decoder and the level-2 encoder twice (one call per half). Each coder works on its patch alone (zero padding at the
  patch border), so the patches of a level are stacked along the batch and each coder runs once per level: 6 coder
  calls instead of 11, the same function. Stitching the patch outputs back is one copy in channels_last.
- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights), so the state dict stays the one of dbis and the
  forward has no weight casts.
- float16: the 3x3 stride-1 convs up to `triton_max_c` channels (default 64: the 32- and 64-channel ResBlocks) run in
  our Triton kernel (triton_conv.py) with the bias, the ReLU and the residual add in its epilogue, so a ResBlock is two
  kernels instead of four. At 128 channels cuDNN stays (as fast as the kernel, and faster compiled).
- float16: the transposed convs (4x4, stride 2, padding 1) in our Triton kernel split by output phase
  (triton_convt.py, `triton_convt`): 0.19 ms instead of cuDNN's 0.51-0.61 ms at 64 -> 32 channels, 1280x720.
- Alternative not kept (`subpixel`): the transposed conv as a 3x3 conv to 4 x Cout channels and a pixel shuffle (the
  same function; slower: 9/4 the MACs and a shuffle copy).
- Numbers (1280x720, A100, bench mode a = fp16 autocast + max-autotune + CUDA graphs): dbis 16.8 ms, batched patches
  alone 16.5, + Triton convs up to 64 channels 14.5, + Triton transposed convs 13.7.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as TC
from . import triton_convt as TT

ENC = (("layer1", "c"), ("layer2", "r"), ("layer3", "r"), ("layer5", "c"), ("layer6", "r"), ("layer7", "r"),
       ("layer9", "c"), ("layer10", "r"), ("layer11", "r"))
DEC = (("layer13", "r"), ("layer14", "r"), ("layer16", "t"), ("layer17", "r"), ("layer18", "r"), ("layer20", "t"),
       ("layer21", "r"), ("layer22", "r"), ("layer24", "c"))
CODERS = (("e1", "encoder_lv1", ENC), ("e2", "encoder_lv2", ENC), ("e3", "encoder_lv3", ENC),
          ("d1", "decoder_lv1", DEC), ("d2", "decoder_lv2", DEC), ("d3", "decoder_lv3", DEC))
# ConvTranspose2d(k=4, s=2, p=1): output 2i + a takes input i + o with kernel tap TAP[a][o + 1] (None: no tap)
TAP = ((3, 1, None), (None, 2, 0))


def subpixel_weight(wt, bias):
    """ConvTranspose2d(4, stride 2, padding 1) weight [Cin, Cout, 4, 4] -> the 3x3 conv weight [4 * Cout, Cin, 3, 3]
    and bias whose pixel_shuffle(2) is the transposed conv (output channel c * 4 + a * 2 + b = phase (a, b) of c)."""
    ci, co = wt.shape[:2]
    w = wt.new_zeros(co, 2, 2, ci, 3, 3)
    for a in range(2):
        for b in range(2):
            for oy in range(3):
                for ox in range(3):
                    ky, kx = TAP[a][oy], TAP[b][ox]
                    if ky is not None and kx is not None:
                        w[:, a, b, :, oy, ox] = wt[:, :, ky, kx].t()
    return w.reshape(4 * co, ci, 3, 3), bias.repeat_interleave(4)


class Conv:
    """One conv of the plan: buffer names of its weight and bias, how it is applied, and (float16 3x3 stride-1 convs
    within the channel limit) the buffer names of the weight and bias of the Triton kernel."""

    def __init__(self, w, b, stride, pad, relu, transpose=False, shuffle=False, tw=None, tb=None):
        self.w, self.b, self.stride, self.pad, self.relu = w, b, stride, pad, relu
        self.transpose, self.shuffle, self.tw, self.tb = transpose, shuffle, tw, tb

    def __call__(self, fw, x, res=None):
        """conv(x) + bias, then ReLU if the conv has one, then + res."""
        if self.transpose and self.tw is not None and TT.usable(x, getattr(fw, self.tw).shape[1]):
            return TT.convt4x4(x, getattr(fw, self.tw), getattr(fw, self.tb))
        if self.tw is not None and not self.transpose and TC.usable(x, getattr(fw, self.tw).shape[1]):
            y = TC.conv3x3(x, getattr(fw, self.tw), getattr(fw, self.tb), None if self.shuffle else res, self.relu)
        else:
            w, b = getattr(fw, self.w), getattr(fw, self.b)
            y = (F.conv_transpose2d if self.transpose else F.conv2d)(x, w, b, self.stride, self.pad)
            y = F.relu(y) if self.relu else y
            if not self.shuffle:
                return y if res is None else y + res
        if self.shuffle:
            y = F.pixel_shuffle(y, 2).contiguous(memory_format=torch.channels_last)
            return y if res is None else y + res
        return y


class FastWeights(nn.Module):
    """The weights of one DMPHN in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, triton_max_c=64, subpixel=False, triton_convt=True):
        super().__init__()
        self._dtype, self._k = dtype, 0
        self._triton = TC.AVAILABLE and dtype == torch.float16
        self._tmax, self._subpixel, self._tconvt = triton_max_c, subpixel, triton_convt
        for short, name, layers in CODERS:
            m = getattr(net, name)
            plan = []
            for lname, kind in layers:
                layer = getattr(m, lname)
                if kind == "r":
                    plan.append(("r", self._conv(layer[0], True), self._conv(layer[2], False)))
                else:
                    plan.append(("c", self._conv(layer, False)))
            setattr(self, "_" + short, plan)

    def _t(self, x, dtype=None, cl=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and cl:
            x = x.contiguous(memory_format=torch.channels_last)
        self.register_buffer(name, x, persistent=False)
        return name

    def _conv(self, conv, relu):
        tr = isinstance(conv, nn.ConvTranspose2d)
        w, b, shuffle = conv.weight, conv.bias, False
        stride, pad = conv.stride[0], conv.padding[0]
        if tr and self._subpixel:
            w, b = subpixel_weight(w.float(), b.float())
            tr, shuffle, stride, pad = False, True, 1, 1
        ci, co = w.shape[1], w.shape[0]
        tw = tb = None
        if self._triton and tr and self._tconvt and conv.kernel_size == (4, 4) and stride == 2 and pad == 1:
            tw = self._t(TT.weight(w), torch.float16, cl=False)
            tb = self._t(b, torch.float32)
        elif (self._triton and not tr and w.shape[-2:] == (3, 3) and stride == 1 and pad == 1
                and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0 and max(ci, co // (4 if shuffle else 1))
                <= self._tmax):
            tw = self._t(TC.weight(w), torch.float16, cl=False)
            tb = self._t(b, torch.float32)
        return Conv(self._t(w), self._t(b), stride, pad, relu, tr, shuffle, tw, tb)


def _run(fw, plan, x):
    for step in plan:
        if step[0] == "r":
            x = step[2](fw, step[1](fw, x), res=x)
        else:
            x = step[1](fw, x)
    return x


def _cl(t):
    return t.contiguous(memory_format=torch.channels_last)


def forward(fw, x):
    """x: [B, 3, H, W], H and W multiples of 8, already shifted by -0.5, float32 -> the decoder_lv1 output (before
    + 0.5), float32."""
    b, _, hh, ww = x.shape
    h, w = hh // 2, ww // 2
    xh = _cl(x.to(fw._dtype))
    n = xh.permute(0, 2, 3, 1)                                            # NHWC view
    p4 = n.reshape(b, 2, h, 2, w, 3).permute(0, 1, 3, 2, 4, 5).reshape(b * 4, h, w, 3).permute(0, 3, 1, 2)
    f = _run(fw, fw._e3, _cl(p4))                                         # [4B, C, h/4, w/4]: quarters (i, j)
    c, hq, wq = f.shape[1:]
    fn = f.permute(0, 2, 3, 1).reshape(b * 2, 2, hq, wq, c).permute(0, 2, 1, 3, 4).reshape(b * 2, hq, 2 * wq, c)
    f3h = fn.permute(0, 3, 1, 2)                                          # [2B, C, h/4, W/4]: halves, channels_last
    r3 = _run(fw, fw._d3, f3h)                                            # [2B, 3, h, W]
    x2 = n.reshape(b * 2, h, ww, 3).permute(0, 3, 1, 2)                   # halves of the frame (a view)
    f2h = _run(fw, fw._e2, _cl(x2 + r3)) + f3h
    f2 = f2h.permute(0, 2, 3, 1).reshape(b, 2 * hq, 2 * wq, c).permute(0, 3, 1, 2)   # halves stacked back (a view)
    r2 = _run(fw, fw._d2, f2)
    f1 = _run(fw, fw._e1, xh + r2) + f2
    return _run(fw, fw._d1, f1).float()
