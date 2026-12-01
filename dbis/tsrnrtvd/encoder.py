"""The encoder of TSRN-RTVD: TSRNN_BT1's SharedEncoder, which sees one frame (features at 1/2, 1/4, 1/8). The full
network (net.py) subclasses TSRNRTVDEncoder, so the weights keep the authors' names (encoder.stem, encoder.level4,
encoder.level8)."""
import torch.nn as nn

from .blocks.common import RB, lrelu


class SharedEncoder(nn.Module):
    """(B, 3, H, W) -> X2 (32 ch, 1/2), F4 (64 ch, 1/4), F8 (96 ch, 1/8)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=True), lrelu())
        self.level4 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=True), lrelu(),
                                    *[RB(64) for _ in range(4)])
        self.level8 = nn.Sequential(nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=True), lrelu(),
                                    *[RB(96) for _ in range(6)])

    def forward(self, x):
        X2 = self.stem(x)
        F4 = self.level4(X2)
        return X2, F4, self.level8(F4)


class TSRNRTVDEncoder(nn.Module):
    """forward(x (n, 3, H, W) in [0, 1], H and W multiples of 8) -> [X2, F4, F8]."""

    def __init__(self, **_):
        super().__init__()
        self.encoder = SharedEncoder()
        self.feature_info = [{"num_chs": 32, "reduction": 2, "module": "encoder.stem"},
                             {"num_chs": 64, "reduction": 4, "module": "encoder.level4"},
                             {"num_chs": 96, "reduction": 8, "module": "encoder.level8"}]

    def forward(self, x):
        return list(self.encoder(x))
