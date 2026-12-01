"""The encoder of MT-RNN: sub_mean and the stages conv1_* (1/1), conv2_* (1/2), conv3_* and conv4_* (1/4, the
bottleneck). The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch
import torch.nn as nn

from .blocks.layers import MeanShift, ResnetBlock, conv, conv_norelu


class MTRNNEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H and W multiples of 4) -> the features of the first recurrent pass (x_d = x,
    the pass's own features in place of the recurrent ones): [1/1 (32 ch), 1/2 (64), 1/4 (128, bottleneck)]."""

    def __init__(self, ch=(32, 64, 128), **_):
        super().__init__()
        c1, c2, c3 = ch
        self.sub_mean = MeanShift()
        self.conv1_1 = conv_norelu(6, c1)
        self.conv1_2, self.conv1_3, self.conv1_4 = (ResnetBlock(c1) for _ in range(3))
        self.conv2_1 = conv(c1, c2, stride=2)
        self.conv2_c = conv_norelu(2 * c2, c2, 1)
        self.conv2_2, self.conv2_3, self.conv2_4 = (ResnetBlock(c2) for _ in range(3))
        self.conv3_1 = conv(c2, c3, stride=2)
        self.conv3_c = conv_norelu(2 * c3, c3, 1)
        self.conv3_2, self.conv3_3, self.conv3_4 = (ResnetBlock(c3) for _ in range(3))
        self.conv4_1, self.conv4_2, self.conv4_3 = (ResnetBlock(c3) for _ in range(3))
        self.feature_info = [{"num_chs": c1, "reduction": 1, "module": "conv1_4"},
                             {"num_chs": c2, "reduction": 2, "module": "conv2_4"},
                             {"num_chs": c3, "reduction": 4, "module": "conv4_3"}]

    def encode(self, x_in, x_d, f1, f2):
        """x_in, x_d mean-shifted (0..255 scale); f1, f2 the recurrent features or None (first pass)."""
        c1 = self.conv1_4(self.conv1_3(self.conv1_2(self.conv1_1(torch.cat([x_in, x_d], 1)))))
        c2 = self.conv2_1(c1)
        c2 = self.conv2_4(self.conv2_3(self.conv2_2(self.conv2_c(torch.cat([c2, c2 if f1 is None else f1], 1)))))
        c3 = self.conv3_1(c2)
        c3 = self.conv3_4(self.conv3_3(self.conv3_2(self.conv3_c(torch.cat([c3, c3 if f2 is None else f2], 1)))))
        c4 = self.conv4_3(self.conv4_2(self.conv4_1(c3)))
        return c1, c2, c4

    def forward(self, x):
        s = self.sub_mean(x * 255.0)
        return list(self.encode(s, s, None, None))
