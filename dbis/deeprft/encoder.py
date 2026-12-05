"""The encoder of DeepRFT: SCM1/SCM2 (inputs at 1/2 and 1/4), feat_extract 0-2, the three encoder stages and FAM1/FAM2.
The full network (net.py) subclasses it, so module names (Encoder, feat_extract, SCM1, ...) match the authors' weights.
feat_extract holds all six convs of the authors' list (3-5 are used by the decoder) to keep their indices.
fast=True (dbisf): the stages are FastStage (blocks/fast.py); weights from net.fold_fast."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv import BasicConv
from .blocks.fast import FastStage
from .blocks.fusion import FAM, SCM
from .blocks.resfft import Stage


class DeepRFTEncoder(nn.Module):
    """forward(x [B, 3, H, W], H and W multiples of 4) -> [res1 (32 ch, 1/1), res2 (64, 1/2), z (128, 1/4)]."""

    def __init__(self, num_res=8, base=32, fast=False, mult=4, **_):
        super().__init__()
        c = base
        S = FastStage if fast else Stage
        self.Encoder = nn.ModuleList([S(c, num_res), S(2 * c, num_res), S(4 * c, num_res)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, 3, 1), BasicConv(c, 2 * c, 3, 2), BasicConv(2 * c, 4 * c, 3, 2),
            BasicConv(4 * c, 2 * c, 4, 2, transpose=True), BasicConv(2 * c, c, 4, 2, transpose=True),
            BasicConv(c, 3, 3, 1, relu=False)])
        self.FAM1, self.SCM1 = FAM(4 * c), SCM(4 * c)
        self.FAM2, self.SCM2 = FAM(2 * c), SCM(2 * c)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "Encoder.2"}]
        self.mult = mult         # replicate padding multiple of the whole-frame path (UniMotionDeblur: 8)

    def encode(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2, z4 = self.SCM2(x_2), self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return res1, res2, z

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return list(self.encode(x))
