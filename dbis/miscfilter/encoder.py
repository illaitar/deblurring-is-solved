"""The encoder of MISCFilter: the multi-scale inputs (SCM1 / SCM2 with FAM1 / FAM2), feat_extract and the three
encoder stages. The full network (net.py) subclasses it, so its modules keep the authors' names. feat_extract holds all
five convs of the authors' ModuleList (3 and 4 are the decoder's transposed convs) so that the indices stay the same."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv import BasicConv
from .blocks.stages import FAM, SCM, EBlock


class MISCFilterEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H, W multiples of 4) -> [res1 (dim ch, 1/1), res2 (2 dim, 1/2), z (4 dim, 1/4)]."""

    def __init__(self, dim=32, num_blocks=(12, 12, 12), **_):
        super().__init__()
        c = dim
        self.dim = dim
        self.Encoder = nn.ModuleList([EBlock(c, num_blocks[0]), EBlock(2 * c, num_blocks[1]),
                                      EBlock(4 * c, num_blocks[2])])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, 3, relu=True, stride=1),
            BasicConv(c, 2 * c, 3, relu=True, stride=2),
            BasicConv(2 * c, 4 * c, 3, relu=True, stride=2),
            BasicConv(8 * c, 2 * c, 4, relu=True, stride=2, transpose=True),
            BasicConv(4 * c, c, 4, relu=True, stride=2, transpose=True),
        ])
        self.FAM1 = FAM(4 * c)
        self.SCM1 = SCM(4 * c)
        self.FAM2 = FAM(2 * c)
        self.SCM2 = SCM(2 * c)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "Encoder.2"}]

    def encode(self, x):
        """-> x_2, x_4 (the downscaled inputs), res1, res2, z."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return x_2, x_4, res1, res2, z

    def forward(self, x):
        return list(self.encode(x)[2:])
