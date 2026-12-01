"""The per-frame encoder of MVSSM: conv_in (a 3x3 conv on every frame, stored as a (1, 3, 3) Conv3d) and two Haar
splits. The full network (net.py) subclasses it, so conv_in and WT keep their names in the weights."""
import torch.nn as nn

from .blocks.common import HWT


class MVSSMEncoder(nn.Module):
    """forward(x (n, 3, h, w), h and w multiples of 4) -> [full size (n, c, h, w), low band at 1/2 (n, c, h/2, w/2),
    high bands at 1/2 (n, 3c, h/2, w/2), low band at 1/4 (n, c, h/4, w/4), high bands at 1/4 (n, 3c, h/4, w/4)]."""

    def __init__(self, channels=64, **_):
        super().__init__()
        self.conv_in = nn.Conv3d(3, channels, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1), bias=True)
        self.WT = HWT(channels)
        self.feature_info = [{"num_chs": channels, "reduction": 1, "module": "conv_in"},
                             {"num_chs": channels, "reduction": 2, "module": "WT (low band)"},
                             {"num_chs": 3 * channels, "reduction": 2, "module": "WT (high bands)"},
                             {"num_chs": channels, "reduction": 4, "module": "WT (low band)"},
                             {"num_chs": 3 * channels, "reduction": 4, "module": "WT (high bands)"}]

    def forward(self, x):
        f = self.conv_in(x[:, :, None])[:, :, 0]
        low1, high1 = self.WT(f)
        low2, high2 = self.WT(low1)
        return [f, low1, high1, low2, high2]
