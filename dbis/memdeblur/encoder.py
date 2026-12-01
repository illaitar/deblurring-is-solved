"""The per-frame encoder of MemDeblur: the downsampling module (conv5x5 + two RDB_DS) that every frame goes through
before the recurrent passes. The full network (net.py) subclasses it, so its weights keep the name downsampling.*."""
import torch.nn as nn

from .blocks.common import RDB_DS, conv5x5


class MemDeblurEncoder(nn.Module):
    """forward(x (n, 3, h, w), centred input as the network sees it) -> [(n, 48, h/4, w/4)]; h, w multiples of 4."""

    def __init__(self, **_):
        super().__init__()
        n_feats = 16
        self.downsampling = nn.Sequential(conv5x5(3, 3, stride=1), RDB_DS(3, 16, 3), RDB_DS(12, int(n_feats * 3 / 2), 3))
        self.feature_info = [{"num_chs": 48, "reduction": 4, "module": "downsampling"}]

    def forward(self, x):
        return [self.downsampling(x)]
