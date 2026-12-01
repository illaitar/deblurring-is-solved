"""ResidualBlockNoBN of BasicSR (basicsr/archs/arch_util.py): conv-ReLU-conv plus the identity."""
import torch.nn as nn


class ResidualBlockNoBN(nn.Module):
    def __init__(self, num_feat=64, res_scale=1):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale


def make_layer(num_block, num_feat):
    return nn.Sequential(*[ResidualBlockNoBN(num_feat) for _ in range(num_block)])
