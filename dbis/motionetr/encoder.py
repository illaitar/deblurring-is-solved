"""The encoder of Motion-ETR: the exposure-trajectory network offset_net (OffsetNet_quad) up to its bottleneck. The full
network (net.py, MotionETR) subclasses it, so its weights keep the authors' names (offset_net.*)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.offsetnet import OffsetNet_quad


class MotionETREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/2 (16 ch), 1/4 (32), 1/8 (64)]: the features of the trajectory U-Net
    for the input replicate-padded to a multiple of 8."""
    mult = 8

    def __init__(self, nf=16, n_offset=15, **_):
        super().__init__()
        self.offset_net = OffsetNet_quad(3, nf, n_offset)
        self.feature_info = [{"num_chs": nf, "reduction": 2, "module": "offset_net.conv_1"},
                             {"num_chs": nf * 2, "reduction": 4, "module": "offset_net.conv_2"},
                             {"num_chs": nf * 4, "reduction": 8, "module": "offset_net.bottleneck_1"}]

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return list(self.offset_net.features(x))
