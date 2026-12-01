"""The full network of ConvIR: ConvIR (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the
authors' checkpoint -> our state dict). See dbis/convir/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.layers import BasicConv
from .blocks.stages import DBlock
from .encoder import ConvIREncoder


class ConvIR(Restorer, ConvIREncoder):
    """ConvIR (num_res=16 = ConvIR-L of the motion-deblurring release). forward(x) takes [B, 3, H, W] in [0, 1],
    replicate-pads to a multiple of 32 (as the benchmark adapter; the authors pad to 32 too) and returns the
    full-resolution output (outputs[2] of the authors). Defaults of restore: whole frame, fp16 autocast (the precision
    the benchmark chose for both leaderboard rows).
    fast=True (dbisf): the same weights through blocks/fast.py (weights prepared once per precision in channels_last,
    32-channel 3x3 convs in Triton with bias, GELU and residual fused, the dynamic filters as depthwise filters, no
    coarse outputs); inference only."""
    kind = "image"
    train_checkpoint = ("EBlock", "DBlock")

    def __init__(self, num_res=16, base_channel=32, fast=False):
        super().__init__(num_res, base_channel)
        c = base_channel
        self.fast = fast
        self.Decoder = nn.ModuleList([DBlock(4 * c, num_res), DBlock(2 * c, num_res), DBlock(c, num_res)])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1, 1), BasicConv(2 * c, c, 1, 1)])
        self.ConvsOut = nn.ModuleList([BasicConv(4 * c, 3, 3, 1, relu=False), BasicConv(2 * c, 3, 3, 1, relu=False)])

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16")

    def multi(self, x):
        """x padded -> the authors' three outputs [1/4, 1/2, 1/1]."""
        x_2, x_4, res1, res2, z = self.encode(x)
        z = self.Decoder[0](z)
        o4 = self.ConvsOut[0](z) + x_4
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], 1)))
        o2 = self.ConvsOut[1](z) + x_2
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], 1)))
        return [o4, o2, self.feat_extract[5](z) + x]

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16, **kw):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype, **kw))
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
        if self.fast:
            return fastpath.forward(self, self._fast_weights(x), x)[..., :h, :w]
        return self.multi(x)[2][..., :h, :w]

    def train_forward(self, x):
        """Training: [B, 3, H, W] (H, W multiples of 32) -> the three outputs (multi-scale loss)."""
        return self.multi(x)


def fold(sd):
    """The authors' state dict (key "model" of convir_gopro.pkl / convir_rsblur.pkl) -> ours: the same tensors
    ("module." prefixes dropped; BatchNorm running stats and num_batches_tracked kept), float32 (int64 stays)."""
    out = {}
    for k, v in sd.items():
        k = k[7:] if k.startswith("module.") else k
        out[k] = (v.float() if v.is_floating_point() else v).contiguous()
    return out
