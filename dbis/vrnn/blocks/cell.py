"""The recurrent cell of VRNN (VRNN.py RNNcell): encoder to 1/4 resolution, concatenation with the hidden state, a
chain of residual dense blocks (RDNet), and the next hidden state."""
import torch
import torch.nn as nn

from .rdb import RDB, RDNet, conv3x3, conv5x5


class RNNcell(nn.Module):
    def __init__(self, n_blocks=9, n_feats=16):
        super().__init__()
        self.n_feats, self.n_blocks = n_feats, n_blocks
        self.F_B0 = conv5x5(3, n_feats)
        self.F_B1 = nn.Sequential(RDB(n_feats, n_feats, 3), conv5x5(n_feats, 2 * n_feats, stride=2))
        self.F_B2 = nn.Sequential(RDB(2 * n_feats, 2 * n_feats, 3), conv5x5(2 * n_feats, 4 * n_feats, stride=2))
        self.F_R = RDNet(5 * n_feats, 2 * n_feats, 3, n_blocks)
        self.F_h = nn.Sequential(conv3x3(5 * n_feats, n_feats), RDB(n_feats, n_feats, 3), conv3x3(n_feats, n_feats))

    def encode(self, x):
        """x (n, 3, h, w) -> [16 @ 1, 32 @ 1/2, 64 @ 1/4]."""
        f0 = self.F_B0(x)
        f1 = self.F_B1(f0)
        return [f0, f1, self.F_B2(f1)]

    def forward(self, x, s_last):
        out = self.F_R(torch.cat([self.encode(x)[2], s_last], dim=1))
        return out, self.F_h(out)
