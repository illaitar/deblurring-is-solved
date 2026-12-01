"""MMP-Net: the frozen U-Net that predicts the motion-magnitude prior (one channel in [0, 1]) from the blurry frame
(the authors' model/UNet.py, bilinear upsampling, BatchNorm in eval mode)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RDB


class DoubleConv(nn.Module):
    def __init__(self, cin, cout, mid=None):
        super().__init__()
        mid = mid or cout
        self.double_conv = nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1), nn.BatchNorm2d(mid), nn.ReLU(inplace=True),
                                         nn.Conv2d(mid, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), DoubleConv(cin, cout))

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(cin, cout)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        dy, dx = x2.size(2) - x1.size(2), x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], 1))


class OutConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv9x9 = nn.Conv2d(3, 16, 9, padding=4, bias=True)
        self.inc = DoubleConv(16, 16)
        self.down1, self.down2, self.down3, self.down4 = Down(16, 32), Down(32, 64), Down(64, 128), Down(128, 128)
        self.up1, self.up2, self.up3, self.up4 = Up(256, 64), Up(128, 32), Up(64, 16), Up(32, 16)
        self.refine = RDB(16, 8, 3)
        self.outc = OutConv(16, 1)

    def forward(self, x):
        x1 = self.inc(self.conv9x9(x))
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(self.down4(x4), x4)
        x = self.up4(self.up3(self.up2(x, x3), x2), x1)
        return torch.sigmoid(self.outc(self.refine(x)))
