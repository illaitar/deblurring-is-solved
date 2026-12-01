"""The full MT-RNN network (the encoder of encoder.py, then the decoder) and fold(). See dbis/mtrnn/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.layers import MeanShift, ResnetBlock, conv_norelu, upconv
from .encoder import MTRNNEncoder


class MTRNN(Restorer, MTRNNEncoder):
    """Multi-temporal recurrent U-Net: one network applied `iters` times, each pass taking the blurred input, the
    previous estimate and the decoder features at 1/2 and 1/4 of the previous pass. forward(x [B, 3, H, W] in [0, 1])
    -> the last estimate; replicate-padded to a multiple of 4 inside, as the benchmark adapter does. Defaults of
    restore: the whole frame, float32, 6 iterations (the authors' test.py).
    fast=True (dbisf): the same weights through blocks/fast.py (full resolution in float16 on [0, 1] images with the
    biases / 255, the 1/2 and 1/4 scales in bfloat16 for their range, mean shifts folded, the last upsampling as a
    sub-pixel conv, weights prepared once per precision in channels_last, Triton 3x3 convs at full resolution);
    default precision fp16 (precision="fp32": everything in float32); inference only."""
    kind = "image"
    train_checkpoint = ("ResnetBlock",)

    def __init__(self, ch=(32, 64, 128), iters=6, fast=False):
        super().__init__(ch)
        c1, c2, c3 = ch
        self.iters = iters
        self.fast = fast
        self.conv5_1 = upconv(c3, c2)
        self.conv5_c = conv_norelu(2 * c2, c2, 1)
        self.conv5_2, self.conv5_3, self.conv5_4 = (ResnetBlock(c2) for _ in range(3))
        self.conv6_1 = upconv(c2, c1)
        self.conv6_c = conv_norelu(2 * c1, c1, 1)
        self.conv6_2, self.conv6_3, self.conv6_4 = (ResnetBlock(c1) for _ in range(3))
        self.img_prd = conv_norelu(c1, 3)
        self.add_mean = MeanShift()

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16") if self.fast else super()._defaults()

    def step(self, x_in, x_d, f1, f2):
        """One pass in the authors' units (0..255; x_in already mean-shifted) -> (estimate, f1, f2)."""
        c1, c2, c4 = self.encode(x_in, self.sub_mean(x_d), f1, f2)
        c5 = self.conv5_4(self.conv5_3(self.conv5_2(self.conv5_c(torch.cat([self.conv5_1(c4), c2], 1)))))
        c6 = self.conv6_4(self.conv6_3(self.conv6_2(self.conv6_c(torch.cat([self.conv6_1(c5), c1], 1)))))
        return self.add_mean(self.img_prd(c6) + x_in), c5, c4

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

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 4 or w % 4:
            x = F.pad(x, (0, -w % 4, 0, -h % 4), mode="replicate")
        if self.fast:
            return fastpath.forward(self, self._fast_weights(x), x.float())[..., :h, :w]
        lr = x * 255.0
        x_in = self.sub_mean(lr)
        y, f1, f2 = lr, None, None
        for _ in range(self.iters):
            y, f1, f2 = self.step(x_in, y, f1, f2)
        return (y / 255.0)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (model_best.pt, a plain state dict) -> ours: the same tensors and names."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
