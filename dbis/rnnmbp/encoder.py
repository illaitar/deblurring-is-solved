"""The encoder of RNN-MBP: the per-frame shallow feature cell (conv + CAB), which sees only the current frame. The
full network (net.py, RNNMBP) subclasses it, so its weights keep the name shallow_cell."""
import torch.nn as nn

from .blocks.mbp import ShallowCell


class RNNMBPEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], RGB) -> [n_feats ch at 1/1]: the shallow features of the authors (their input
    convention applied inside: BGR, x - 0.5)."""

    def __init__(self, n_features=96, **_):
        super().__init__()
        self.shallow_cell = ShallowCell(n_features)
        self.feature_info = [{"num_chs": n_features, "reduction": 1, "module": "shallow_cell"}]

    @staticmethod
    def to_authors(x):
        """RGB in [0, 1] -> the authors' input (BGR, centralized: x - 0.5)."""
        return x.flip(-3) - 0.5

    def forward(self, x):
        return [self.shallow_cell(self.to_authors(x))]
