"""The frequency-selection parts of FSNet: Gap (global low/high split), Patch_ap (per-patch split), SFconv (selective
fusion of the two bands) and dynamic_filter (learned low-pass filter + SFconv). Names as in the authors' layers.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import AvgPool2d


class Gap(nn.Module):
    def __init__(self, in_channel):
        super().__init__()
        self.fscale_d = nn.Parameter(torch.zeros(in_channel))
        self.fscale_h = nn.Parameter(torch.zeros(in_channel))
        self.gap = AvgPool2d(base_size=80)

    def forward(self, x):
        x_d = self.gap(x)
        x_h = (x - x_d) * (self.fscale_h[None, :, None, None] + 1.)
        x_d = x_d * self.fscale_d[None, :, None, None]
        return x_d + x_h


class Patch_ap(nn.Module):  # noqa: N801  (authors' name, kept for the weights)
    def __init__(self, inchannel, patch_size):
        super().__init__()
        self.ap = AvgPool2d(base_size=80)
        self.patch_size = patch_size
        self.channel = inchannel * patch_size ** 2
        self.h = nn.Parameter(torch.zeros(self.channel))
        self.l = nn.Parameter(torch.zeros(self.channel))

    def forward(self, x):
        b, c, H, W = x.shape
        p = self.patch_size
        # 'b c (p1 w1) (p2 w2) -> b (c p1 p2) w1 w2'
        px = x.view(b, c, p, H // p, p, W // p).permute(0, 1, 2, 4, 3, 5).reshape(b, c * p * p, H // p, W // p)
        low = self.ap(px)
        out = (px - low) * self.h[None, :, None, None] + low * self.l[None, :, None, None]
        return out.view(b, c, p, p, H // p, W // p).permute(0, 1, 2, 4, 3, 5).reshape(b, c, H, W)


class SFconv(nn.Module):
    def __init__(self, features, M=2, r=2, L=32):
        super().__init__()
        d = max(int(features / r), L)
        self.features = features
        self.fc = nn.Conv2d(features, d, 1, 1, 0)
        self.fcs = nn.ModuleList([nn.Conv2d(d, features, 1, 1, 0) for _ in range(M)])
        self.softmax = nn.Softmax(dim=1)
        self.gap = AvgPool2d(base_size=80)
        self.out = nn.Conv2d(features, features, 1, 1, 0)

    def forward(self, low, high):
        fea_z = self.fc(self.gap(low + high))
        att = self.softmax(torch.cat([self.fcs[0](fea_z), self.fcs[1](fea_z)], dim=1))
        high_att, low_att = torch.chunk(att, 2, dim=1)
        return self.out(high * high_att + low * low_att)


class dynamic_filter(nn.Module):  # noqa: N801
    def __init__(self, inchannels, kernel_size=3, group=8):
        super().__init__()
        self.kernel_size = kernel_size
        self.group = group
        self.conv = nn.Conv2d(inchannels, group * kernel_size ** 2, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Softmax(dim=-2)
        self.lamb_l = nn.Parameter(torch.zeros(inchannels))     # unused in forward, kept for the weights
        self.lamb_h = nn.Parameter(torch.zeros(inchannels))
        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.modulate = SFconv(inchannels)

    def forward(self, x):
        identity_input = x
        low_filter = self.bn(self.conv(self.ap(x)))
        n, c, h, w = x.shape
        k2 = self.kernel_size ** 2
        x = F.unfold(self.pad(x), kernel_size=self.kernel_size).reshape(n, self.group, c // self.group, k2, h * w)
        n, c1, p, q = low_filter.shape
        low_filter = self.act(low_filter.reshape(n, c1 // k2, k2, p * q).unsqueeze(2))
        low_part = torch.sum(x * low_filter, dim=3).reshape(n, c, h, w)
        return self.modulate(low_part, identity_input - low_part)
