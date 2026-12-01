"""The encoder of ChaIR: feat_extract, SCM1/2, FAM1/2 and the three encoder stages. The full network (net.py)
subclasses it and adds the decoder, so every module keeps the authors' name in the weights."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv import BasicConv
from .blocks.resblock import EBlock
from .blocks.scm import FAM, SCM


class ChaIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (32 ch), 1/2 (64), 1/4 (128)] for the input padded to a multiple of 4
    as the network pads it. feat_extract holds all six convs of the authors' ModuleList (indices 3 to 5 are used by
    the decoder), so the weight names stay unchanged."""

    def __init__(self, num_res=16, pad_mode="replicate", **_):
        super().__init__()
        c = 32
        self.mult, self.pad_mode = 4, pad_mode
        self.Encoder = nn.ModuleList([EBlock(c, num_res), EBlock(c * 2, num_res), EBlock(c * 4, num_res)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, kernel_size=3, relu=True, stride=1),
            BasicConv(c, c * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(c * 2, c * 4, kernel_size=3, relu=True, stride=2),
            BasicConv(c * 4, c * 2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(c * 2, c, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(c, 3, kernel_size=3, relu=False, stride=1)])
        self.FAM1 = FAM(c * 4)
        self.SCM1 = SCM(c * 4)
        self.FAM2 = FAM(c * 2)
        self.SCM2 = SCM(c * 2)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": c * 2, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": c * 4, "reduction": 4, "module": "Encoder.2"}]

    def _padded(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return F.pad(x, (0, pw, 0, ph), mode=self.pad_mode) if (ph or pw) else x

    def encode(self, x):
        """x padded -> (x_2, x_4, [res1, res2, z]): the half and quarter inputs and the three encoder features."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return x_2, x_4, [res1, res2, z]

    def forward(self, x):
        return self.encode(self._padded(x))[2]
