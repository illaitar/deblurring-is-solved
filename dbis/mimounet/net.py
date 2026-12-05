"""The full network of MIMO-UNet / MIMO-UNet+: MIMOUNet (encoder.py, then AFF fusion and the decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> our state dict). See dbis/mimounet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.layers import BasicConv
from .blocks.stages import AFF, DBlock
from .encoder import MIMOUNetEncoder


class MIMOUNet(Restorer, MIMOUNetEncoder):
    """MIMO-UNet (num_res=8) or MIMO-UNet+ (num_res=20; its Dropout2d is the identity at inference and is left out).
    centered=True: ID-Blau's retrained checkpoints (input - 0.5, output + 0.5). forward(x) takes [B, 3, H, W] in [0, 1],
    replicate-pads to a multiple of 4 (as the benchmark adapter; the authors' eval.py does not pad, GoPro needs none)
    and returns the full-resolution output (outputs[2] of the authors). Defaults of restore: whole frame, fp16 autocast
    (the precision the benchmark chose for all leaderboard rows of this family).
    fast=True (dbisf): the same weights through blocks/fast.py (weights prepared once per precision in channels_last,
    the AFF 1x1 convs at the scale of each input, no coarse outputs); inference only.
    bias=False, mult=8, precision="fp32": dbis-MIMO-UNet-UniMotionDeblur, the DeepRFTv3 fork's MIMOUNet (num_res 8,
    every conv without bias) as its benchmark adapter runs it (replicate pad to 8, float32)."""
    kind = "image"
    train_checkpoint = ("EBlock", "DBlock")

    def __init__(self, num_res=8, centered=False, base_channel=32, fast=False, bias=True, mult=4, precision="fp16"):
        super().__init__(num_res, centered, base_channel, bias, mult)
        c, b = base_channel, bias
        self.fast = fast
        self.precision = precision
        self.Decoder = nn.ModuleList([DBlock(4 * c, num_res, b), DBlock(2 * c, num_res, b), DBlock(c, num_res, b)])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1, 1, b), BasicConv(2 * c, c, 1, 1, b)])
        self.ConvsOut = nn.ModuleList([BasicConv(4 * c, 3, 3, 1, b, relu=False),
                                       BasicConv(2 * c, 3, 3, 1, b, relu=False)])
        self.AFFs = nn.ModuleList([AFF(7 * c, c, b), AFF(7 * c, 2 * c, b)])

    def _defaults(self):
        return dict(super()._defaults(), precision=self.precision)

    def multi(self, x):
        """x padded, in the network's range -> the authors' three outputs [1/4, 1/2, 1/1]."""
        x_2, x_4, res1, res2, z = self.encode(x)
        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)
        z = self.Decoder[0](z)
        o4 = self.ConvsOut[0](z) + x_4
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], 1)))
        o2 = self.ConvsOut[1](z) + x_2
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], 1)))
        return [o4, o2, self.feat_extract[5](z) + x]

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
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
        x, (h, w) = self.pad(inp)
        x = x - 0.5 if self.centered else x
        if self.fast:
            y = fastpath.forward(self, self._fast_weights(x), x)[..., :h, :w]
        else:
            y = self.multi(x)[2][..., :h, :w]
        return y + 0.5 if self.centered else y

    def train_forward(self, x):
        """Training: [B, 3, H, W] (H, W multiples of 4) -> the three outputs in the [0, 1] range (multi-scale loss)."""
        ys = self.multi(x - 0.5 if self.centered else x)
        return [y + 0.5 for y in ys] if self.centered else ys


_FORK = {".main.conv1.": ".main.0.main.0.", ".main.conv2.": ".main.1.main.0."}   # DeepRFTv3 fork: ResBlock convs


def fold(sd):
    """The authors' state dict (key "model" of MIMO-UNet*.pkl / RealBlur.pkl, "model_state" of ID-Blau's .pth,
    "params_ema" of the DeepRFTv3 fork's UniMotionDeblur checkpoint) -> ours: the same tensors ("module." prefixes
    dropped; the fork's ResBlock convs main.conv1 / main.conv2 renamed main.0.main.0 / main.1.main.0), float32."""
    out = {}
    for k, v in sd.items():
        k = k[7:] if k.startswith("module.") else k
        for a, b in _FORK.items():
            k = k.replace(a, b)
        out[k] = v.float().contiguous()
    return out
