"""The per-frame encoder of VRNN: the two recurrent cells (cell: forward in time, cell1: backward). The full network
(net.py, VRNN) subclasses it, so the weights keep the authors' names (cell.*, cell1.*)."""
import torch.nn as nn

from .blocks.cell import RNNcell


class VRNNEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 4) -> [16 @ 1, 32 @ 1/2, 64 @ 1/4]: the features the
    forward cell takes from a frame before the recurrence (F_B0, F_B1, F_B2)."""

    def __init__(self, n_blocks=18, n_feats=16, **_):
        super().__init__()
        self.cell = RNNcell(n_blocks, n_feats)
        self.cell1 = RNNcell(n_blocks, n_feats)
        self.feature_info = [{"num_chs": n_feats, "reduction": 1, "module": "cell.F_B0"},
                             {"num_chs": 2 * n_feats, "reduction": 2, "module": "cell.F_B1"},
                             {"num_chs": 4 * n_feats, "reduction": 4, "module": "cell.F_B2"}]

    def forward(self, x):
        return self.cell.encode(x)
