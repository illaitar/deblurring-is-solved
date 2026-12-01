"""The encoder of DBN (the network's first half): early fusion of the 5 stacked frames (F0) and three stride-2 stages.
The full network (net.py, DBN) subclasses it, so its modules keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv_bn import conv_bn


class DBNEncoder(nn.Module):
    """forward(x (b, num_frames, 3, h, w) in [0, 1]) -> [f0 (b, c, h, w), f1 (b, 2c, h/2, w/2), f2 (b, 4c, h/4, w/4),
    f3 (b, 8c, h/8, w/8)], c = inner_channels; h and w multiples of 8."""

    def __init__(self, num_frames=5, in_channels=3, inner_channels=64, **_):
        super().__init__()
        n, ci, c = num_frames, in_channels, inner_channels
        self.num_frames, self.in_channels, self.inner_channels = n, ci, c
        self.F0 = conv_bn(n * ci, c, 5, 1, 2)
        self.D1 = conv_bn(c, c, 3, 2, 1)
        self.F1_1 = conv_bn(c, 2 * c)
        self.F1_2 = conv_bn(2 * c, 2 * c)
        self.D2 = conv_bn(2 * c, 4 * c, 3, 2, 1)
        self.F2_1 = conv_bn(4 * c, 4 * c)
        self.F2_2 = conv_bn(4 * c, 4 * c)
        self.F2_3 = conv_bn(4 * c, 4 * c)
        self.D3 = conv_bn(4 * c, 8 * c, 3, 2, 1)
        self.F3_1 = conv_bn(8 * c, 8 * c)
        self.F3_2 = conv_bn(8 * c, 8 * c)
        self.F3_3 = conv_bn(8 * c, 8 * c)
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "F0"},
                             {"num_chs": 2 * c, "reduction": 2, "module": "F1_2"},
                             {"num_chs": 4 * c, "reduction": 4, "module": "F2_3"},
                             {"num_chs": 8 * c, "reduction": 8, "module": "F3_3"}]

    def encode(self, x):
        b, n, c, h, w = x.shape
        f0 = F.relu(self.F0(x.reshape(b, n * c, h, w)))
        f1 = F.relu(self.F1_2(F.relu(self.F1_1(F.relu(self.D1(f0))))))
        f2 = F.relu(self.F2_3(F.relu(self.F2_2(F.relu(self.F2_1(F.relu(self.D2(f1))))))))
        f3 = F.relu(self.F3_3(F.relu(self.F3_2(F.relu(self.F3_1(F.relu(self.D3(f2))))))))
        return [f0, f1, f2, f3]

    def forward(self, x):
        return self.encode(x)
