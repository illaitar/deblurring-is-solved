"""The decoder of VRNN (VRNN.py Reconstructor): two transposed convs back to full resolution with RDBs, a 5x5 to RGB."""
import torch.nn as nn

from .rdb import RDB, conv5x5


class Reconstructor(nn.Module):
    def __init__(self, ff=2, fb=2, n_feats=16):
        super().__init__()
        rel = ff + 1 + fb
        self.model = nn.Sequential(
            nn.ConvTranspose2d(5 * n_feats * rel, 2 * n_feats, 3, stride=2, padding=1, output_padding=1),
            RDB(2 * n_feats, n_feats, 3),
            nn.ConvTranspose2d(2 * n_feats, n_feats, 3, stride=2, padding=1, output_padding=1),
            RDB(n_feats, n_feats, 3),
            conv5x5(n_feats, 3))

    def forward(self, x):
        return self.model(x)
