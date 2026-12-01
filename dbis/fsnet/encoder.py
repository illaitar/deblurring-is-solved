"""The encoder of FSNet: the multi-scale inputs (SCM1/2), the three encoder stages and their merges (FAM1/2).
feat_extract is one ModuleList in the authors' weights (indices 0-2 encoder, 3-5 decoder), so it is built whole here;
the encoder uses entries 0-2. The full network (net.py) subclasses this class, so the names stay the authors'."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.heads import FAM, SCM
from .blocks.layers import BasicConv
from .blocks.resblock import EBlock, EBlock1


class FSNetEncoder(nn.Module):
    """forward(x [B, 3, H, W], H and W multiples of 8 after padding) -> [res1 (32 ch, 1/1), res2 (64, 1/2), z (128, 1/4)]."""

    def __init__(self, num_res=16, base_channel=32, **_):
        super().__init__()
        b = base_channel
        self.Encoder = nn.ModuleList([EBlock1(b, num_res), EBlock(b * 2, num_res), EBlock(b * 4, num_res)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, b, kernel_size=3, relu=True, stride=1),
            BasicConv(b, b * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(b * 2, b * 4, kernel_size=3, relu=True, stride=2),
            BasicConv(b * 4, b * 2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(b * 2, b, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(b, 3, kernel_size=3, relu=False, stride=1),
        ])
        self.FAM1 = FAM(b * 4)
        self.SCM1 = SCM(b * 4)
        self.FAM2 = FAM(b * 2)
        self.SCM2 = SCM(b * 2)
        self.feature_info = [{"num_chs": b, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": b * 2, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": b * 4, "reduction": 4, "module": "Encoder.2"}]
        self.mult = 8

    def encode(self, x):
        """x already padded to a multiple of 8. Returns (res1, res2, z, x_2, x_4)."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return res1, res2, z, x_2, x_4

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="reflect")
        return list(self.encode(x)[:3])
