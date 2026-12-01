"""Blocks of Inception-ResNet-v2 (pretrainedmodels/models/inceptionresnetv2.py, Cadene), the part DeblurGAN-v2 uses
(up to mixed_7a). Same module names as the original, so the weights keep their keys."""
import torch
import torch.nn as nn

from .norm import BatchNorm


class BasicConv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding=0, batch_stats=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel_size, stride, padding, bias=False)
        self.bn = BatchNorm(cout, eps=0.001, batch_stats=batch_stats)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Mixed_5b(nn.Module):
    def __init__(self, bs=True):
        super().__init__()
        B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
        self.branch0 = B(192, 96, 1, 1)
        self.branch1 = nn.Sequential(B(192, 48, 1, 1), B(48, 64, 5, 1, 2))
        self.branch2 = nn.Sequential(B(192, 64, 1, 1), B(64, 96, 3, 1, 1), B(96, 96, 3, 1, 1))
        self.branch3 = nn.Sequential(nn.AvgPool2d(3, stride=1, padding=1, count_include_pad=False), B(192, 64, 1, 1))

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)), 1)


class Block35(nn.Module):
    def __init__(self, scale=0.17, bs=True):
        super().__init__()
        B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
        self.scale = scale
        self.branch0 = B(320, 32, 1, 1)
        self.branch1 = nn.Sequential(B(320, 32, 1, 1), B(32, 32, 3, 1, 1))
        self.branch2 = nn.Sequential(B(320, 32, 1, 1), B(32, 48, 3, 1, 1), B(48, 64, 3, 1, 1))
        self.conv2d = nn.Conv2d(128, 320, 1, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv2d(torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1))
        return self.relu(out * self.scale + x)


class Mixed_6a(nn.Module):
    def __init__(self, bs=True):
        super().__init__()
        B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
        self.branch0 = B(320, 384, 3, 2)
        self.branch1 = nn.Sequential(B(320, 256, 1, 1), B(256, 256, 3, 1, 1), B(256, 384, 3, 2))
        self.branch2 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), 1)


class Block17(nn.Module):
    def __init__(self, scale=0.10, bs=True):
        super().__init__()
        B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
        self.scale = scale
        self.branch0 = B(1088, 192, 1, 1)
        self.branch1 = nn.Sequential(B(1088, 128, 1, 1), B(128, 160, (1, 7), 1, (0, 3)), B(160, 192, (7, 1), 1, (3, 0)))
        self.conv2d = nn.Conv2d(384, 1088, 1, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.conv2d(torch.cat((self.branch0(x), self.branch1(x)), 1))
        return self.relu(out * self.scale + x)


class Mixed_7a(nn.Module):
    def __init__(self, bs=True):
        super().__init__()
        B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
        self.branch0 = nn.Sequential(B(1088, 256, 1, 1), B(256, 384, 3, 2))
        self.branch1 = nn.Sequential(B(1088, 256, 1, 1), B(256, 288, 3, 2))
        self.branch2 = nn.Sequential(B(1088, 256, 1, 1), B(256, 288, 3, 1, 1), B(288, 320, 3, 2))
        self.branch3 = nn.MaxPool2d(3, stride=2)

    def forward(self, x):
        return torch.cat((self.branch0(x), self.branch1(x), self.branch2(x), self.branch3(x)), 1)
