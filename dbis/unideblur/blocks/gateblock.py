"""ResGateBlock of util_basicblock.py (the kernel branch of UniDeblur-B, on the spectra): 1x1 conv to 2C, 3x3
depthwise conv, x1 * GELU(x2), 1x1 conv, residual."""
import torch.nn as nn


class ResGateBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.conv2 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=False)
        self.act = nn.GELU()
        self.conv3 = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, inp):
        x1, x2 = self.conv2(self.conv1(inp)).chunk(2, dim=1)
        return self.conv3(x1 * self.act(x2)) + inp
