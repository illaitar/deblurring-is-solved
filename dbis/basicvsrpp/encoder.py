"""The per-frame encoder of BasicVSR++ (deblurring, is_low_res_input=False): two stride-2 convs and five residual
blocks (features at 1/4 of the frame size), before flow estimation and propagation. The full network (net.py) subclasses
it, so its weights keep the name feat_extract."""
import torch.nn as nn

from .blocks.residual import ResidualBlocksWithInputConv


class BasicVSRPlusPlusEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 4) -> [(n, mid_channels, h/4, w/4)]."""

    def __init__(self, mid_channels=64, **_):
        super().__init__()
        self.feat_extract = nn.Sequential(
            nn.Conv2d(3, mid_channels, 3, 2, 1), nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, 2, 1), nn.LeakyReLU(negative_slope=0.1, inplace=True),
            ResidualBlocksWithInputConv(mid_channels, mid_channels, 5))
        self.feature_info = [{"num_chs": mid_channels, "reduction": 4, "module": "feat_extract"}]

    def forward(self, x):
        return [self.feat_extract(x)]
