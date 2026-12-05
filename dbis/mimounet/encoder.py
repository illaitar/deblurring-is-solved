"""The encoder of MIMO-UNet: the input pyramid (1, 1/2, 1/4, nearest), SCM1/SCM2, the stem and the two strided convs
(feat_extract 0-2), FAM1/FAM2 and the three EBlocks. The full network (net.py) subclasses it, so the modules keep the
authors' names (feat_extract holds all six convs of the authors' list, the decoder uses 3-5).
bias=False: the bias-free convs of the DeepRFTv3 fork (UniMotionDeblur checkpoint); mult: the replicate padding
multiple (4; 8 for the UniMotionDeblur model, as its benchmark adapter pads)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.layers import BasicConv
from .blocks.stages import FAM, SCM, EBlock


class MIMOUNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [res1 (32 ch, 1/1), res2 (64, 1/2), z (128, 1/4)] for the input padded
    (replicate) to a multiple of mult (4 by default), as the network pads it."""
    mult = 4

    def __init__(self, num_res=8, centered=False, base_channel=32, bias=True, mult=4, **_):
        super().__init__()
        c, b = base_channel, bias
        self.centered = centered
        self.mult = mult
        self.Encoder = nn.ModuleList([EBlock(c, num_res, b), EBlock(2 * c, num_res, b), EBlock(4 * c, num_res, b)])
        self.feat_extract = nn.ModuleList([
            BasicConv(3, c, 3, 1, b), BasicConv(c, 2 * c, 3, 2, b), BasicConv(2 * c, 4 * c, 3, 2, b),
            BasicConv(4 * c, 2 * c, 4, 2, b, transpose=True), BasicConv(2 * c, c, 4, 2, b, transpose=True),
            BasicConv(c, 3, 3, 1, b, relu=False)])
        self.FAM1, self.SCM1 = FAM(4 * c, b), SCM(4 * c, b)
        self.FAM2, self.SCM2 = FAM(2 * c, b), SCM(2 * c, b)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "Encoder.0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "Encoder.1"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "Encoder.2"}]

    def pad(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return (F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x), (h, w)

    def encode(self, x):
        """x padded, in the network's range -> (x_2, x_4, res1, res2, z)."""
        x_2 = F.interpolate(x, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        z2, z4 = self.SCM2(x_2), self.SCM1(x_4)
        res1 = self.Encoder[0](self.feat_extract[0](x))
        res2 = self.Encoder[1](self.FAM2(self.feat_extract[1](res1), z2))
        z = self.Encoder[2](self.FAM1(self.feat_extract[2](res2), z4))
        return x_2, x_4, res1, res2, z

    def forward(self, x):
        x, _ = self.pad(x)
        return list(self.encode(x - 0.5 if self.centered else x)[2:])
