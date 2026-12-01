"""model.py ResnetBlock (conv1 relu -> conv2 linear, no inner skip) and DenseBlock (nested skip connections)."""
import torch
import torch.nn as nn

from .tfops import Conv


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1, self.conv2 = Conv(c, c, 3), Conv(c, c, 3)

    def forward(self, x):
        return self.conv2(torch.relu(self.conv1(x)))


class DenseBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.d1, self.d2, self.d3, self.d4 = (ResBlock(c) for _ in range(4))

    def forward(self, x):
        n1 = self.d1(x)
        n2 = self.d2(x + n1)
        n3 = self.d3(x + n1 + n2)
        n4 = self.d4(x + n1 + n2 + n3)
        return x + n1 + n2 + n3 + n4
