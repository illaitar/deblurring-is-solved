"""The encoder of DBGAN's generator: the first conv and the RRDB trunk (with its shortcut). The full network (net.py)
subclasses it and appends the two output convs to the same nn.Sequential `model`, so the weights keep the authors'
names (model.0, model.1.sub1.*, model.1.sub2.0, model.2, model.4)."""
import torch.nn as nn

from .blocks.rrdb import Trunk


class DBGANEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [features at full resolution, nf channels, after the trunk]."""

    def __init__(self, nf=64, nb=16, gc=32, **_):
        super().__init__()
        self.model = nn.Sequential(nn.Conv2d(3, nf, 3, padding=1), Trunk(nf, nb, gc))
        self.feature_info = [{"num_chs": nf, "reduction": 1, "module": "model.1"}]

    def encode(self, x):
        return [self.model[1](self.model[0](x))]

    def forward(self, x):
        return self.encode(x)
