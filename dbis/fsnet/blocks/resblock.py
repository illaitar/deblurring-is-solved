"""ResBlock of FSNet and the stage containers built from it (EBlock/DBlock: a chain; EBlock1/DBlock1: a small U-Net
at the full scale, the authors' Unet). Names as in the authors' FSNet.py / layers.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .frequency import Gap, Patch_ap, dynamic_filter
from .layers import BasicConv


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, filter=False):  # noqa: A002
        super().__init__()
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True)
        self.conv2 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        self.filter = filter
        self.dyna = dynamic_filter(in_channel // 2) if filter else nn.Identity()
        self.dyna_2 = dynamic_filter(in_channel // 2, kernel_size=5) if filter else nn.Identity()
        self.localap = Patch_ap(in_channel // 2, patch_size=2)
        self.global_ap = Gap(in_channel // 2)

    def forward(self, x):
        out = self.conv1(x)
        if self.filter:
            k3, k5 = torch.chunk(out, 2, dim=1)
            out = torch.cat((self.dyna(k3), self.dyna_2(k5)), dim=1)
        non_local, local = torch.chunk(out, 2, dim=1)
        out = torch.cat((self.global_ap(non_local), self.localap(local)), dim=1)
        return self.conv2(out) + x


class Unet(nn.Module):
    def __init__(self, in_channel, out_channel, num_res):
        super().__init__()
        self.layers = nn.ModuleList([ResBlock(in_channel, out_channel) for _ in range(num_res - 1)])
        self.layers.append(ResBlock(in_channel, out_channel, filter=True))
        self.down = nn.Conv2d(in_channel, in_channel, kernel_size=2, stride=2, groups=in_channel)
        self.num_res = num_res
        self.conv = nn.Conv2d(in_channel * 2, in_channel, kernel_size=1, stride=1)

    def forward(self, x):
        res = x
        for i, layer in enumerate(self.layers):
            if i == self.num_res // 4:
                skip = x
                x = self.down(x)
            if i == self.num_res - self.num_res // 4:
                x = F.interpolate(x, res.shape[2:], mode="bilinear", align_corners=False)
                x = self.conv(torch.cat((x, skip), dim=1))
            x = layer(x)
        return x + res


class _Chain(nn.Module):
    def __init__(self, channel, num_res=8):
        super().__init__()
        layers = [ResBlock(channel, channel) for _ in range(num_res - 1)]
        layers.append(ResBlock(channel, channel, filter=True))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class EBlock(_Chain):
    pass


class DBlock(_Chain):
    pass


class _UStage(nn.Module):
    def __init__(self, channel, num_res=8):
        super().__init__()
        self.layers = Unet(channel, channel, num_res)

    def forward(self, x):
        return self.layers(x)


class EBlock1(_UStage):
    pass


class DBlock1(_UStage):
    pass
