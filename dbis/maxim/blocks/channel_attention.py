"""Channel attention: the squeeze-and-excitation layer, RCAB (encoder/decoder) and RDCAB (bottleneck)."""
import torch.nn as nn
import torch.nn.functional as F

from .gmlp import MlpBlock
from .ops import Conv, LayerNorm


class CALayer(nn.Module):
    def __init__(self, c, reduction=4, bias=True):
        super().__init__()
        self.Conv_0 = Conv(c, c // reduction, 1, bias=bias)
        self.Conv_1 = Conv(c // reduction, c, 1, bias=bias)

    def forward(self, x):
        y = x.mean(dim=(1, 2), keepdim=True)
        return x * self.Conv_1(F.relu(self.Conv_0(y))).sigmoid()


class RCAB(nn.Module):
    """LayerNorm, conv 3x3, leaky ReLU, conv 3x3, channel attention, residual."""

    def __init__(self, c, reduction=4, lrelu_slope=0.2, bias=True):
        super().__init__()
        self.slope = lrelu_slope
        self.LayerNorm = LayerNorm(c)
        self.conv1 = Conv(c, c, 3, bias=bias)
        self.conv2 = Conv(c, c, 3, bias=bias)
        self.channel_attention = CALayer(c, reduction, bias)

    def forward(self, x):
        y = F.leaky_relu(self.conv1(self.LayerNorm(x)), self.slope)
        return self.channel_attention(self.conv2(y)) + x


class RDCAB(nn.Module):
    """Residual dense channel attention block of the bottleneck."""

    def __init__(self, c, reduction=16, bias=True):
        super().__init__()
        self.LayerNorm = LayerNorm(c)
        self.channel_mixing = MlpBlock(c, c, bias)
        self.channel_attention = CALayer(c, reduction, bias)

    def forward(self, x):
        return x + self.channel_attention(self.channel_mixing(self.LayerNorm(x)))
