"""The encoder of IRNeXt: SCM1/2, FAM1/2, feat_extract (all six convs live here so their weight names stay
feat_extract.0-5; the encoder uses 0-2) and Encoder.0-2. IRNeXt (net.py) subclasses it."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv import BasicConv
from .blocks.resblock import Stage
from .blocks.scm import FAM, SCM


class IRNeXtEncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> [res1 (32 ch, 1/1), res2 (64, 1/2), z (128, 1/4, after Encoder.2)] for the input
    padded to a multiple of 32 as the network pads it."""

    def __init__(self, num_res=14, pad="replicate", **_):
        super().__init__()
        c = 32
        self.pad_mode = pad
        self.mult = 32
        self.Encoder = nn.ModuleList([Stage(c, num_res), Stage(2 * c, num_res), Stage(4 * c, num_res)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, 3, 1, relu=True), BasicConv(c, 2 * c, 3, 2, relu=True),
            BasicConv(2 * c, 4 * c, 3, 2, relu=True),
            BasicConv(4 * c, 2 * c, 4, 2, relu=True, transpose=True), BasicConv(2 * c, c, 4, 2, relu=True, transpose=True),
            BasicConv(c, 3, 3, 1, relu=False)])
        self.FAM1, self.SCM1 = FAM(4 * c), SCM(4 * c)
        self.FAM2, self.SCM2 = FAM(2 * c), SCM(2 * c)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "Encoder.2"}]

    def _padded(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return F.pad(x, (0, pw, 0, ph), mode=self.pad_mode) if (ph or pw) else x

    def encode(self, x):
        """x already padded -> (x_2, x_4, res1, res2, z)."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2, z4 = self.SCM2(x_2), self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return x_2, x_4, res1, res2, z

    def forward(self, x):
        return list(self.encode(self._padded(x))[2:])
