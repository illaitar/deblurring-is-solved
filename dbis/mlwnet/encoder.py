"""The encoder of MLWNet (the authors' Encoder: feature_embed, b1..b4 of NAFBlocks, down1..down3). The full network
(net.py) subclasses it and keeps it under the name `encoder`, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.common import tlc_window
from .blocks.nafblock import NAFBlock


class Encoder(nn.Module):
    def __init__(self, dim=64, num_blocks=(1, 2, 4, 24), tlc=False):
        super().__init__()
        self.feature_embed = nn.Conv2d(3, dim, 3, padding=1)
        for s in range(4):
            c = dim * 2 ** s
            setattr(self, f"b{s + 1}", nn.Sequential(*[NAFBlock(c, tlc_window(tlc, s)) for _ in range(num_blocks[s])]))
            if s < 3:
                setattr(self, f"down{s + 1}", nn.Conv2d(c, 2 * c, 2, 2))

    def forward(self, x):
        x1 = self.b1(self.feature_embed(x))
        x2 = self.b2(self.down1(x1))
        x3 = self.b3(self.down2(x2))
        x4 = self.b4(self.down3(x3))
        return x4, x3, x2, x1


class MLWNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1, 1/2, 1/4, 1/8] features of the input replicate-padded to a multiple
    of 16 (as the benchmark pads it)."""
    mult = 16

    def __init__(self, dim=64, tlc=False, **_):
        super().__init__()
        self.encoder = Encoder(dim, (1, 2, 4, 24), tlc)
        self.feature_info = [{"num_chs": dim * 2 ** s, "reduction": 2 ** s, "module": f"encoder.b{s + 1}"}
                             for s in range(4)]

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) else x

    def forward(self, x):
        x4, x3, x2, x1 = self.encoder(self.pad(x))
        return [x1, x2, x3, x4]
