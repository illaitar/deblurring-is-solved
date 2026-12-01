"""The full network of IRNeXt and fold() (identity: the authors' names are kept). See dbis/irnext/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.conv import BasicConv
from .blocks.resblock import Stage
from .encoder import IRNeXtEncoder


class IRNeXt(Restorer, IRNeXtEncoder):
    """Three-scale U-Net of ResBlocks with deep-pool dynamic filters. num_res 14 (gopro14.pkl) or 16 (gopro.pkl).
    forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (the third of the authors' outputs), the input
    padded to a multiple of 32 (pad="replicate" as the benchmark, "reflect" as the authors' eval.py) and cropped back.
    Defaults of restore(): whole frame, batch 1, fp16 autocast (the benchmark preset)."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, num_res=14, pad="replicate"):
        super().__init__(num_res, pad)
        c = 32
        self.Decoder = nn.ModuleList([Stage(4 * c, num_res), Stage(2 * c, num_res), Stage(c, num_res)])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1, 1, relu=True), BasicConv(2 * c, c, 1, 1, relu=True)])
        self.ConvsOut = nn.ModuleList([BasicConv(4 * c, 3, 3, 1, relu=False), BasicConv(2 * c, 3, 3, 1, relu=False)])

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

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

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.multi_forward(self._padded(x))[2][..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "model" of gopro14.pkl / gopro.pkl) -> ours: the same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
