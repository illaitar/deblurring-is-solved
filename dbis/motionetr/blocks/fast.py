"""The inference path of dbisf-Motion-ETR (MotionETR(fast=True)): the network of dbis with the same weights, computed
with fewer and cheaper kernels.

- Deformable convolutions: the 12 trajectory-guided deformable 3x3 convs (4 per decoder, 32 channels at full
  resolution) run in our Triton kernel (triton_dcn.py): bilinear sampling along the trajectory and the tensor-core
  product in one kernel, ReLU and residual add in its epilogue; torchvision's deform_conv2d (float32 under autocast)
  writes a 9 x 32-channel float32 im2col per pixel and runs a GEMM. The trajectory offsets of a level are modulated
  once (offset_modulation, float32, as the authors) and laid out pixel-major for the kernel.
- Patches as a batch: the level-3 encoder runs once on the four quarters stacked along the batch, the level-3 decoder
  and the level-2 encoder once on the two halves (each coder works on its patch alone, zero padding at the patch border,
  so this is the same function; the deformable sampling of a half stays inside the half, as the authors' slices do).
- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights); the state dict stays the one of dbis.
- float16: the 3x3 stride-1 zero-padded convs up to 64 channels in our Triton conv (triton_conv.py, bias, ReLU and
  residual add in the epilogue), the 4x4 stride-2 transposed convs in our phase-split Triton kernel (triton_convt.py);
  both kernels are dbisf-DMPHN-1-2-4's (DMPHN is Motion-ETR's restoration network), under this package's op names.
- The image sums that feed the encoders (img + r3, img + r2) and the final img + r1 are formed in float32 from the
  float32 input, as under the authors' autocast.
- Numbers (1280x720, A100, fp16 autocast): dbis eager 89.6 ms, dbisf eager 23.0 ms; bench mode a (max-autotune +
  CUDA graphs) 18.9 ms against the authors' 141.4 ms (their best valid mode, b, same GPU). A deformable conv: 0.54 ms
  (torchvision 6.5 ms).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from . import triton_conv as TC
from . import triton_convt as TT
from . import triton_dcn as TD
from .dmphn import offset_modulation

ENC = (("layer1", "c"), ("layer2", "r"), ("layer3", "r"), ("layer5", "c"), ("layer6", "r"), ("layer7", "r"),
       ("layer9", "c"), ("layer10", "r"), ("layer11", "r"))
DEC = (("layer13", "r"), ("layer14", "r"), ("layer16", "t"), ("layer17", "r"), ("layer18", "r"), ("layer20", "t"))
CODERS = (("e1", "encoder_lv1", ENC), ("e2", "encoder_lv2", ENC), ("e3", "encoder_lv3", ENC),
          ("d1", "decoder_lv1", DEC), ("d2", "decoder_lv2", DEC), ("d3", "decoder_lv3", DEC))


def _act(y, act):
    if act == "relu":
        return F.relu(y)
    if act == "lrelu":
        return F.leaky_relu(y, 0.2)
    return y


class Conv:
    """One conv of the plan: buffer names of its weight and bias, its padding (zero inside the conv, or an explicit
    reflect / replicate pad before it), its activation, and (float16) the buffers of the Triton kernel."""

    def __init__(self, w, b, stride, pad, act, transpose=False, tw=None, tb=None, padmode=None, padspec=None):
        self.w, self.b, self.stride, self.pad, self.act = w, b, stride, pad, act
        self.transpose, self.tw, self.tb, self.padmode, self.padspec = transpose, tw, tb, padmode, padspec

    def __call__(self, fw, x, res=None):
        """act(conv(x) + bias) + res."""
        if self.tw is not None:
            tw = getattr(fw, self.tw)
            if self.transpose and TT.usable(x, tw.shape[1]):
                y = _act(TT.convt4x4(x, tw, getattr(fw, self.tb)), self.act)
                return y if res is None else y + res
            if not self.transpose and TC.usable(x, tw.shape[1]):
                fuse = self.act in (None, "relu")
                y = TC.conv3x3(x, tw, getattr(fw, self.tb), res if fuse else None, self.act == "relu")
                if fuse:
                    return y
                y = _act(y, self.act)
                return y if res is None else y + res
        if self.padmode is not None:
            x = F.pad(x, self.padspec, mode=self.padmode)
        w, b = getattr(fw, self.w), getattr(fw, self.b)
        y = _act((F.conv_transpose2d if self.transpose else F.conv2d)(x, w, b, self.stride, self.pad), self.act)
        return y if res is None else y + res


class DCN:
    """One trajectory-guided deformable conv: Triton (float16) or torchvision (the dbis op)."""

    def __init__(self, w, b, tw=None, tb=None):
        self.w, self.b, self.tw, self.tb = w, b, tw, tb

    def __call__(self, fw, x, om, relu=False, res=None):
        """om: the modulated offsets [N, H, W, 18] float32, pixel-major."""
        if self.tw is not None and TD.usable(x, getattr(fw, self.tw).shape[1]):
            return TD.dcn3x3(x, om, getattr(fw, self.tw), getattr(fw, self.tb), res, relu)
        y = torchvision.ops.deform_conv2d(x, om.permute(0, 3, 1, 2), getattr(fw, self.w), getattr(fw, self.b),
                                          padding=1)
        y = F.relu(y) if relu else y
        return y if res is None else y + res


class FastWeights(nn.Module):
    """The weights of one Motion-ETR in one precision and layout, and the plan of convs that uses them."""

    def __init__(self, net, dtype, triton_max_c=64, triton_convt=True, triton_dcn=True):
        super().__init__()
        self._dtype, self._k = dtype, 0
        self._triton = TC.AVAILABLE and dtype == torch.float16
        self._tmax, self._tconvt, self._tdcn = triton_max_c, triton_convt, triton_dcn
        d = net.deblur_net
        for short, name, layers in CODERS:
            m = getattr(d, name)
            plan = []
            for lname, kind in layers:
                layer = getattr(m, lname)
                if kind == "r":
                    plan.append(("r", self._conv(layer[0], "relu"), self._conv(layer[2], None)))
                else:
                    plan.append(("c", self._conv(layer, None)))
            setattr(self, "_" + short, plan)
            if short.startswith("d"):
                setattr(self, "_" + short + "_dcn", [(self._dcn(getattr(m, f"dcn_{i}_0")),
                                                      self._dcn(getattr(m, f"dcn_{i}_1"))) for i in (5, 6)])
                setattr(self, "_" + short + "_out", self._conv(m.layer24, None))
                setattr(self, "_" + short + "_ratio", self._t(m.ratio_3, torch.float32))
        on = net.offset_net
        self._on = {}
        for name in ("conv_1", "conv_2", "conv_3"):
            seq = getattr(on, name)
            first = self._conv(seq[1], "relu", "reflect", tuple(seq[0].padding))
            blocks = [(self._conv(rb.conv_block[1], "relu", "replicate", tuple(rb.conv_block[0].padding)),
                       self._conv(rb.conv_block[4], None, "replicate", tuple(rb.conv_block[3].padding)))
                      for rb in seq[3]]
            self._on[name] = (first, blocks)
        for name in ("bottleneck_1", "bottleneck_2", "bottleneck_3"):
            bn = getattr(on, name)
            self._on[name] = (self._conv(bn.conv1, "lrelu"), self._conv(bn.conv2, "lrelu"))
        self._on["uconv_1"] = self._conv(on.uconv_1, "lrelu")
        self._on["uconv_2"] = self._conv(on.uconv_2, "lrelu")
        self._on["uconv_3"] = self._conv(on.uconv_3, "relu")
        self._on["conv_out_0"] = self._conv(on.conv_out_0, None)

    def _t(self, x, dtype=None, cl=True):
        name = f"t{self._k}"
        self._k += 1
        x = x.detach().to(dtype or self._dtype)
        if x.dim() == 4 and cl:
            x = x.contiguous(memory_format=torch.channels_last)
        self.register_buffer(name, x, persistent=False)
        return name

    def _conv(self, conv, act, padmode=None, padspec=None):
        tr = isinstance(conv, nn.ConvTranspose2d)
        w, b = conv.weight, conv.bias
        stride, pad = conv.stride[0], conv.padding[0]
        ci, co = (w.shape[0], w.shape[1]) if tr else (w.shape[1], w.shape[0])
        tw = tb = None
        if (self._triton and tr and self._tconvt and conv.kernel_size == (4, 4) and stride == 2 and pad == 1
                and ci % 16 == 0 and co % 16 == 0):
            tw = self._t(TT.weight(w), torch.float16, cl=False)
            tb = self._t(b, torch.float32)
        elif (self._triton and not tr and padmode is None and w.shape[-2:] == (3, 3) and stride == 1 and pad == 1
                and ci % 16 == 0 and co % 16 == 0 and co & (co - 1) == 0 and max(ci, co) <= self._tmax):
            tw = self._t(TC.weight(w), torch.float16, cl=False)
            tb = self._t(b, torch.float32)
        return Conv(self._t(w), self._t(b), stride, pad, act, tr, tw, tb, padmode, padspec)

    def _dcn(self, m):
        tw = tb = None
        if self._triton and self._tdcn:
            tw = self._t(TD.weight(m.weight), torch.float16, cl=False)
            tb = self._t(m.bias, torch.float32)
        return DCN(self._t(m.weight, cl=False), self._t(m.bias), tw, tb)


def _run(fw, plan, x):
    for step in plan:
        if step[0] == "r":
            x = step[2](fw, step[1](fw, x), res=x)
        else:
            x = step[1](fw, x)
    return x


def _cl(t):
    return t.contiguous(memory_format=torch.channels_last)


def _offset_net(fw, net, x):
    """OffsetNet_quad on x (compute precision, channels_last) -> its 4-channel output (start and end point)."""
    p = fw._on

    def tri(name, y):
        first, blocks = p[name]
        y = first(fw, y)
        for c1, c2 in blocks:
            y = c2(fw, c1(fw, y), res=y)
        return y

    def bott(name, y):
        c1, c2 = p[name]
        return c2(fw, c1(fw, y))

    d1 = tri("conv_1", _cl(net.offset_net.todepth(x)))
    d2 = tri("conv_2", d1)
    d3 = bott("bottleneck_1", tri("conv_3", d2))
    u = bott("bottleneck_2", torch.cat((p["uconv_1"](fw, d3), d2), 1))
    u = bott("bottleneck_3", torch.cat((p["uconv_2"](fw, u), d1), 1))
    return p["conv_out_0"](fw, p["uconv_3"](fw, u))


def _decoder(fw, short, x, om):
    x = _run(fw, getattr(fw, "_" + short), x)
    for c0, c1 in getattr(fw, "_" + short + "_dcn"):
        x = c1(fw, c0(fw, x, om, relu=True), om, res=x)
    return getattr(fw, "_" + short + "_out")(fw, x)


def _om(fw, short, off):
    """The modulated offsets of one decoder, pixel-major [B, H, W, 18] float32."""
    ratio = getattr(fw, getattr(fw, "_" + short + "_ratio"))
    return offset_modulation(off, ratio).permute(0, 2, 3, 1).contiguous()


def forward(fw, net, x):
    """x: [B, 3, H, W] float32, H and W multiples of 8 -> the restored image, float32 (the authors' img + r1)."""
    b, _, hh, ww = x.shape
    h, w = hh // 2, ww // 2
    dt = fw._dtype
    xh = _cl(x.to(dt))
    out = _offset_net(fw, net, xh)
    s = out[:, :2].float().contiguous()
    e = out[:, 2:].float().contiguous()
    s0, e0 = net.offset_net.quad_traj(s, e)
    off = torch.cat((s, s0, torch.zeros_like(s), e0, e), 1)
    n = xh.permute(0, 2, 3, 1)                                            # NHWC view
    p4 = n.reshape(b, 2, h, 2, w, 3).permute(0, 1, 3, 2, 4, 5).reshape(b * 4, h, w, 3).permute(0, 3, 1, 2)
    f = _run(fw, fw._e3, _cl(p4))                                         # [4B, C, h/4, w/4]: quarters (i, j)
    c, hq, wq = f.shape[1:]
    fn = f.permute(0, 2, 3, 1).reshape(b * 2, 2, hq, wq, c).permute(0, 2, 1, 3, 4).reshape(b * 2, hq, 2 * wq, c)
    f3h = fn.permute(0, 3, 1, 2)                                          # [2B, C, h/4, W/4]: halves, channels_last
    r3 = _decoder(fw, "d3", f3h, _om(fw, "d3", off).reshape(b * 2, h, ww, 18))   # [2B, 3, h, W]
    x2 = x.reshape(b, 3, 2, h, ww).permute(0, 2, 1, 3, 4).reshape(b * 2, 3, h, ww)   # halves, float32
    f2h = _run(fw, fw._e2, _cl((x2 + r3.float()).to(dt))) + f3h
    f2 = f2h.permute(0, 2, 3, 1).reshape(b, 2 * hq, 2 * wq, c).permute(0, 3, 1, 2)   # halves stacked back (a view)
    r2 = _decoder(fw, "d2", f2, _om(fw, "d2", off))
    f1 = _run(fw, fw._e1, _cl((x + r2.float()).to(dt))) + f2
    return x + _decoder(fw, "d1", f1, _om(fw, "d1", off)).float()
