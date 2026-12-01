"""The encoder of ESTRNN: the per-frame part of its RNN cell (F_B0, F_B1, F_B2: features at 1, 1/2 and 1/4, before
the hidden state joins). The full network (net.py) subclasses it, so the weights keep these names."""
import torch.nn as nn

from .blocks.rdb import RDB_DS, conv5x5


class ESTRNNEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], RGB) -> [c ch at 1, 2c at 1/2, 4c at 1/4]; h, w multiples of 4.
    The input is converted as the network does (BGR if bgr, minus 0.5)."""

    def __init__(self, n_features=16, activation="gelu", bgr=True, **_):
        super().__init__()
        c = n_features
        self.n_feats, self.bgr = c, bgr
        self.F_B0 = conv5x5(3, c)
        self.F_B1 = RDB_DS(c, c, 3, activation)
        self.F_B2 = RDB_DS(2 * c, int(c * 3 / 2), 3, activation)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "F_B0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "F_B1"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "F_B2"}]

    def prep(self, x):
        """[0, 1] RGB -> the authors' input: (BGR if trained on it) - 0.5 (their centralize + normalize)."""
        return (x.flip(-3) if self.bgr else x) - 0.5

    def encode(self, x):
        f0 = self.F_B0(x)
        f1 = self.F_B1(f0)
        return [f0, f1, self.F_B2(f1)]

    def forward(self, x):
        return self.encode(self.prep(x))
