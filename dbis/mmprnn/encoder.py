"""The encoder of MMP-RNN: the front of its RNN cell, which sees only the current frame (MMP-Net prior, F_B0 scaled by
MMAM, F_B1, F_B2). The full network (net.py) subclasses it with the full cell, so the weights keep the names cell.*."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.cell import CellFront


class MMPRNNEncoder(nn.Module):
    """forward(x (n, 3, h, w) RGB in [0, 1]) -> [18 ch at 1, 36 at 1/2, 36 at 1/4]. h and w are replicate-padded to a
    multiple of 4 (the authors' code needs it and does not pad) and the features keep the padded size."""
    _cell = CellFront

    def __init__(self, n_features=18, n_blocks_a=9, bgr=False, **_):
        super().__init__()
        self.n_feats, self.bgr = n_features, bgr
        self.cell = self._cell(n_feats=n_features, n_blocks_a=n_blocks_a)
        self.feature_info = [{"num_chs": n_features, "reduction": 1, "module": "cell.MMAM1"},
                             {"num_chs": 2 * n_features, "reduction": 2, "module": "cell.F_B1"},
                             {"num_chs": 2 * n_features, "reduction": 4, "module": "cell.F_B2"}]

    def norm(self, x):
        """[0, 1] RGB -> the network's input: channels flipped for BGR-trained weights, minus 0.5 (the authors'
        (x - 127.5) / 255)."""
        return (x.flip(-3) if self.bgr else x) - 0.5

    @staticmethod
    def pad(x):
        h, w = x.shape[-2:]
        ph, pw = -h % 4, -w % 4
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x):
        return self.cell.front(self.pad(self.norm(x.float())))
