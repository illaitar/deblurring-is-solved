"""The encoder of FMIMO-UNet: the shallow feature convs of the three scales (feat_extract 0-2), the SCM / FAM input
injections and the three encoder stages. The full network (net.py, FMIMOUNet) subclasses it, so its modules keep the
authors' names in the weights."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.layers import FAM, SCM, BasicConv, ResStack


class FMIMOUNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H, W multiples of 4) -> [1/1 (width ch), 1/2 (2 width), 1/4 (4 width)]:
    the outputs of the three encoder stages (Encoder 0, 1, 2)."""

    def __init__(self, width=32, num_res=8, **_):
        super().__init__()
        c = width
        self.Encoder = nn.ModuleList([ResStack(c, num_res), ResStack(c * 2, num_res), ResStack(c * 4, num_res)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, 3, 1, relu=True),
            BasicConv(c, c * 2, 3, 2, relu=True),
            BasicConv(c * 2, c * 4, 3, 2, relu=True),
            BasicConv(c * 4, c * 2, 4, 2, relu=True, transpose=True),
            BasicConv(c * 2, c, 4, 2, relu=True, transpose=True),
            BasicConv(c, 3, 3, 1, relu=False)])
        self.FAM1 = FAM(c * 4)
        self.SCM1 = SCM(c * 4)
        self.FAM2 = FAM(c * 2)
        self.SCM2 = SCM(c * 2)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": c * 2, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": c * 4, "reduction": 4, "module": "Encoder.2"}]
        self.mult = 4

    def encode(self, x):
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2, z4 = self.SCM2(x_2), self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return [res1, res2, z]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
