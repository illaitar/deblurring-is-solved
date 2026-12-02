"""The full network of IRNeXt and fold() (identity: the authors' names are kept). See dbis/irnext/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.conv import BasicConv
from .blocks.resblock import Stage
from .encoder import IRNeXtEncoder


class IRNeXt(Restorer, IRNeXtEncoder):
    """Three-scale U-Net of ResBlocks with deep-pool dynamic filters. num_res 14 (gopro14.pkl) or 16 (gopro.pkl).
    forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (the third of the authors' outputs), the input
    padded to a multiple of 32 (pad="replicate" as the benchmark, "reflect" as the authors' eval.py) and cropped back.
    Defaults of restore(): whole frame, batch 1, fp16 autocast (the benchmark preset).
    fast=True (dbisf): the same weights through blocks/fast.py (weights prepared once per precision in channels_last,
    the dynamic filter as a depthwise conv with its BatchNorm and scales folded, no coarse outputs, optional Triton
    convs with fused epilogues at 32 and 64 channels); restore() then compiles by default (fast_compile: a torch.compile mode or False).
    Inference only."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, num_res=14, pad="replicate", fast=False, triton=True, fast_compile="max-autotune"):
        """triton: True (Triton convs up to 64 channels), False, or the largest channel count they take."""
        super().__init__(num_res, pad)
        c = 32
        self.fast = fast
        self.fast_triton = triton
        self.fast_compile = fast_compile
        self.Decoder = nn.ModuleList([Stage(4 * c, num_res), Stage(2 * c, num_res), Stage(c, num_res)])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1, 1, relu=True), BasicConv(2 * c, c, 1, 1, relu=True)])
        self.ConvsOut = nn.ModuleList([BasicConv(4 * c, 3, 3, 1, relu=False), BasicConv(2 * c, 3, 3, 1, relu=False)])

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def restore(self, frames, *, compile=None, **kw):  # noqa: A002
        """Restorer.restore(); compile=None: dbis eager, dbisf its own fast_compile mode."""
        if compile is None:
            compile = self.fast_compile if self.fast and self.fast_compile else False  # noqa: A001
        return Restorer.restore(self, frames, compile=compile, **kw)

    def multi_forward(self, x):
        """x padded -> the authors' three outputs [1/4, 1/2, 1/1] (their training loss uses all three)."""
        x_2, x_4, res1, res2, z = self.encode(x)
        outs = []
        z = self.Decoder[0](z)
        outs.append(self.ConvsOut[0](z) + x_4)
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], dim=1)))
        outs.append(self.ConvsOut[1](z) + x_2)
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], dim=1)))
        outs.append(self.feat_extract[5](z) + x)
        return outs

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype, triton=bool(self.fast_triton),
                                                              triton_max_c=64 if self.fast_triton is True
                                                              else int(self.fast_triton or 32)))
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
        if self.fast:                 # the precision follows autocast; inside, each op runs in the dtype it is given
            fw = self._fast_weights(x)
            with torch.autocast(x.device.type, enabled=False):
                return fastpath.forward(self, fw, self._padded(x.float()))[..., :h, :w]
        return self.multi_forward(self._padded(x))[2][..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "model" of gopro14.pkl / gopro.pkl) -> ours: the same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
