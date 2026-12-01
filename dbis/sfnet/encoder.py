"""The encoder of SFNet: the input pyramid (SCM1/2), feat_extract, FAM1/2 and the three encoder stages. The full
network (net.py) subclasses it, so the weights keep the authors' names. feat_extract is the authors' single ModuleList,
so it also holds the three decoder convolutions (indices 3-5), which the encoder does not use."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.layers import BasicConv
from .blocks.stages import EBlock, FAM, SCM


class SFNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (32 ch), 1/2 (64), 1/4 (128)] features of the input replicate-padded
    to a multiple of 8, as the benchmark pads it."""
    mult = 8

    def __init__(self, num_res=16, base_channel=32, tlc=False, **_):
        super().__init__()
        c = base_channel
        self.Encoder = nn.ModuleList([EBlock(c, num_res, tlc), EBlock(c * 2, num_res, tlc), EBlock(c * 4, num_res, tlc)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, kernel_size=3, relu=True, stride=1),
            BasicConv(c, c * 2, kernel_size=3, relu=True, stride=2),
            BasicConv(c * 2, c * 4, kernel_size=3, relu=True, stride=2),
            BasicConv(c * 4, c * 2, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(c * 2, c, kernel_size=4, relu=True, stride=2, transpose=True),
            BasicConv(c, 3, kernel_size=3, relu=False, stride=1),
        ])
        self.FAM1 = FAM(c * 4)
        self.SCM1 = SCM(c * 4)
        self.FAM2 = FAM(c * 2)
        self.SCM2 = SCM(c * 2)
        self.feature_info = [{"num_chs": c * 2 ** i, "reduction": 2 ** i, "module": f"Encoder.{i}"} for i in range(3)]

    def _pad8(self, x):
        h, w = x.shape[-2:]
        m = self.mult
        if h % m or w % m:
            x = F.pad(x, (0, -w % m, 0, -h % m), mode="replicate")
        return x

    def encode(self, x):
        """x already padded. Returns (res1, res2, z (1/4, after Encoder[2]), x_2, x_4)."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2 = self.SCM2(x_2)
        z4 = self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return res1, res2, z, x_2, x_4

    def forward(self, x):
        return list(self.encode(self._pad8(x))[:3])
