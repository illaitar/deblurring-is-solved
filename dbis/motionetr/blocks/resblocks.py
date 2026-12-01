"""Convolutional building blocks of Motion-ETR (models/networks.py of the authors), with the authors' module names."""
import torch.nn as nn


class SpaceToDepth(nn.Module):
    def __init__(self, block_size):
        super().__init__()
        self.bs = block_size

    def forward(self, x):
        n, c, h, w = x.size()
        x = x.view(n, c, h // self.bs, self.bs, w // self.bs, self.bs)
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()
        return x.view(n, c * self.bs ** 2, h // self.bs, w // self.bs)


class ResnetBlock_woNorm(nn.Module):
    """x + conv5(relu(conv5(x))), replicate padding 2."""

    def __init__(self, dim, use_bias=True):
        super().__init__()
        self.conv_block = nn.Sequential(nn.ReplicationPad2d(2), nn.Conv2d(dim, dim, 5, bias=use_bias), nn.ReLU(True),
                                        nn.ReplicationPad2d(2), nn.Conv2d(dim, dim, 5, bias=use_bias))

    def forward(self, x):
        return x + self.conv_block(x)


def TriResblock(c, use_bias=True):
    return nn.Sequential(*[ResnetBlock_woNorm(c, use_bias) for _ in range(3)])


def conv_TriResblock(cin, cout, stride, use_bias=True):
    pad = nn.ReflectionPad2d(2) if stride == 1 else nn.ReflectionPad2d((1, 2, 1, 2))
    return nn.Sequential(pad, nn.Conv2d(cin, cout, 5, stride, 0, bias=use_bias), nn.ReLU(True), TriResblock(cout))


class Bottleneck(nn.Module):
    def __init__(self, c, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c * 2, 1)
        self.lReLU1 = nn.LeakyReLU(0.2, True)
        self.conv2 = nn.Conv2d(c * 2, c, kernel_size, padding=(kernel_size - 1) // 2)
        self.lReLU2 = nn.LeakyReLU(0.2, True)
        self.model = nn.Sequential(self.conv1, self.lReLU1, self.conv2, self.lReLU2)

    def forward(self, x):
        return self.model(x)


def _res2(c):
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1))
