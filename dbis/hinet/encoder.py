"""The encoder of HINet: conv_01 and the five down blocks of stage 1 (features at 1, 1/2, 1/4, 1/8, 1/16). The full
network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.unet import UNetConvBlock


class HINetEncoder(nn.Module):
    def __init__(self, in_chn=3, wf=64, depth=5, relu_slope=0.2, hin_position_left=3, hin_position_right=4, **_):
        super().__init__()
        self.depth = depth
        self.mult = 2 ** (depth - 1)
        self.conv_01 = nn.Conv2d(in_chn, wf, 3, 1, 1)
        self.down_path_1 = nn.ModuleList()
        prev, info = wf, []
        for i in range(depth):
            hin = hin_position_left <= i <= hin_position_right
            self.down_path_1.append(UNetConvBlock(prev, 2 ** i * wf, i + 1 < depth, relu_slope, use_HIN=hin))
            prev = 2 ** i * wf
            info.append({"num_chs": prev, "reduction": 2 ** i, "module": f"down_path_1.{i}"})
        self.feature_info = info

    def encode(self, x):
        """x already padded to a multiple of self.mult -> [skip 1/1, 1/2, 1/4, 1/8, bottleneck 1/16]."""
        x = self.conv_01(x)
        encs = []
        for i, down in enumerate(self.down_path_1):
            if i + 1 < self.depth:
                x, skip = down(x)
                encs.append(skip)
            else:
                x = down(x)
        return encs + [x]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
