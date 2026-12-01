"""GatedCNNBlock of MIRAGE: gated 1x1 convs around a depthwise 7x7 conv whose kernel is generated per image from
the pooled features (dynamic convolution). DropPath is identity at inference and is left out."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedCNNBlock(nn.Module):
    def __init__(self, dim, expansion_ratio=8 / 3, kernel_size=7, conv_ratio=1.0, dynamic_conv=True):
        super().__init__()
        self.norm = nn.BatchNorm2d(dim)
        hidden = int(expansion_ratio * dim)
        self.gic1 = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.act = nn.GELU()
        conv_channels = int(conv_ratio * dim)
        self.split_indices = (hidden, hidden - conv_channels, conv_channels)
        self.dynamic_conv = dynamic_conv
        self.kernel_size = kernel_size
        if dynamic_conv:
            self.kernel_generator = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(conv_channels, conv_channels, 1, bias=False),
                nn.GELU(),
                nn.Conv2d(conv_channels, conv_channels * kernel_size * kernel_size, 1, bias=False))
        else:
            self.cconv = nn.Conv2d(conv_channels, conv_channels, kernel_size, padding=kernel_size // 2,
                                   groups=conv_channels, bias=False)
        self.gic2 = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        shortcut = x
        g, i, c = torch.split(self.gic1(self.norm(x)), self.split_indices, dim=1)
        if self.dynamic_conv:
            b, ch, h, w = c.shape
            k = self.kernel_generator(c).view(b * ch, 1, self.kernel_size, self.kernel_size)
            c = F.conv2d(c.reshape(1, b * ch, h, w), k, padding=self.kernel_size // 2, groups=b * ch)
            c = c.reshape(b, ch, h, w)
        else:
            c = self.cconv(c)
        x = self.gic2(self.act(g / self.temperature) * torch.cat((i, c), dim=1))
        return self.proj_out(x + shortcut)
