"""The full network of RT-Focuser (encoder.py, then the MLIA fusions and the XFuse decoder) and fold() (identity:
the authors' state dict loads as it is). See dbis/rtfocuser/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.ldblock import MLIA, XFuse_Block, up_conv
from .encoder import RTFocuserEncoder


def _i(x, s):
    return F.interpolate(x, scale_factor=s)          # nearest, as the authors


class RTFocuser(Restorer, RTFocuserEncoder):
    """RT-Focuser Standard (dims 16, 32, 128, 160, 256; depths 3, 4, 4, 3, 2; kernels 3, 3, 7, 7, 7).
    forward(x [B, 3, H, W] in [0, 1]): replicate-padded to a multiple of 16 (the benchmark adapter), cropped back.
    BatchNorm in eval mode. Default of restore: the whole frame, float32.
    fast=True (dbisf): the same weights through blocks/fast.py (BatchNorm folded where exact, MLIA branches at the
    scale of their inputs, weights prepared once per precision in channels_last); inference only; default float16."""
    kind = "image"
    train_checkpoint = ("LD_Block", "XFuse_Block", "MLIA")

    def __init__(self, dims=(16, 32, 128, 160, 256), depths=(3, 4, 4, 3, 2), kernels=(3, 3, 7, 7, 7), fast=False):
        super().__init__(dims, depths, kernels)
        self.fast = fast
        d = dims
        self.Up5, self.Up_conv5 = up_conv(d[4], d[3]), XFuse_Block(d[3] * 2, d[3])
        self.Up4, self.Up_conv4 = up_conv(d[3], d[2]), XFuse_Block(d[2] * 2, d[2])
        self.Up3, self.Up_conv3 = up_conv(d[2], d[1]), XFuse_Block(d[1] * 2, d[1])
        self.Up2, self.Up_conv2 = up_conv(d[1], d[0]), XFuse_Block(d[0] * 2, d[0])
        self.Conv_1x1 = nn.Conv2d(d[0], 3, 1)
        ins = list(d[:4])
        self.Msf_8, self.Msf_4 = MLIA(ins, d[3]), MLIA(ins, d[2])
        self.Msf_2, self.Msf_1 = MLIA(ins, d[1]), MLIA(ins, d[0])

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16") if self.fast else super()._defaults()

    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the folded weights of blocks/fast.py for `dtype` on the network's device (done on the first
        forward otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        if self.fast:                 # the weights first: no graph break in the compiled forward
            self.prepare_fast(torch.float16)
            self.prepare_fast(torch.float32)
        super()._compile(mode)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        o1 = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        if self.fast:
            return fastpath.forward(self._fast_weights(o1), o1.float())[..., :h, :w]
        o2 = _i(o1, 0.5)
        o3 = _i(o2, 0.5)
        o4 = _i(o3, 0.5)
        x1, x2, x3, x4, x5 = self.encode(o1)
        x12 = _i(x1, 0.5)
        x13 = _i(x12, 0.5)
        x14 = _i(x13, 0.5)
        x21 = _i(x2, 2)
        x23 = _i(x2, 0.5)
        x24 = _i(x23, 0.5)
        x34 = _i(x3, 0.5)
        x32 = _i(x3, 2)
        x31 = _i(x32, 2)
        x43 = _i(x4, 2)
        x42 = _i(x43, 2)
        x41 = _i(x42, 2)
        f4 = self.Msf_8([x14, x24, x34, x4])
        f3 = self.Msf_4([x13, x23, x3, x43])
        f2 = self.Msf_2([x12, x2, x32, x42])
        f1 = self.Msf_1([x1, x21, x31, x41])
        d = self.Up_conv5(torch.cat((f4, self.Up5(x5)), 1), o4)
        d = self.Up_conv4(torch.cat((f3, self.Up4(d)), 1), o3)
        d = self.Up_conv3(torch.cat((f2, self.Up3(d)), 1), o2)
        d = self.Up_conv2(torch.cat((f1, self.Up2(d)), 1), o1)
        return torch.sigmoid(self.Conv_1x1(d) + o1)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (a plain state dict) -> ours: the same names and tensors (BatchNorm kept unfolded)."""
    return {k: v.float().contiguous() if v.is_floating_point() else v for k, v in sd.items()}
