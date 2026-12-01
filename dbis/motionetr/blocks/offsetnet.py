"""OffsetNet_quad: the exposure-trajectory estimator of Motion-ETR (a small U-Net on the space-to-depth input). It predicts
the start and end point of the motion at every pixel and fills n_offset points along a quadratic trajectory."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .resblocks import Bottleneck, SpaceToDepth, conv_TriResblock


class OffsetNet_quad(nn.Module):
    def __init__(self, input_nc=3, nf=16, n_offset=15):
        super().__init__()
        self.n_offset = n_offset
        self.pad_1 = nn.ReflectionPad2d((1, 2, 1, 2))          # unused by the authors' forward, kept for the names
        self.todepth = SpaceToDepth(2)
        self.conv_1 = conv_TriResblock(input_nc * 4, nf, 1)
        self.conv_2 = conv_TriResblock(nf, nf * 2, 2)
        self.conv_3 = conv_TriResblock(nf * 2, nf * 4, 2)
        self.bottleneck_1 = Bottleneck(nf * 4)
        self.uconv_1 = nn.ConvTranspose2d(nf * 4, nf * 2, 4, 2, 1)
        self.bottleneck_2 = Bottleneck(nf * 4)
        self.uconv_2 = nn.ConvTranspose2d(nf * 4, nf, 4, 2, 1)
        self.bottleneck_3 = Bottleneck(nf * 2)
        self.uconv_3 = nn.ConvTranspose2d(nf * 2, nf * 2, 4, 2, 1)
        self.conv_out_0 = nn.Conv2d(nf * 2, 4, 5, 1, 2)

    def features(self, x):
        d1 = self.conv_1(self.todepth(x))
        d2 = self.conv_2(d1)
        d3 = self.bottleneck_1(self.conv_3(d2))
        return d1, d2, d3

    def quad_traj(self, o10, o12):
        b, _, h, w = o10.shape
        n = self.n_offset // 2
        t = (torch.arange(1, n, dtype=torch.float32, device=o10.device) / n).view(-1, 1, 1, 1)
        o10 = o10.view(b, 1, 2, h, w)
        o12 = o12.unsqueeze(1)
        o12n = 0.5 * ((t + t ** 2) * o12 - (t - t ** 2) * o10)
        o10n = 0.5 * ((t + t ** 2) * o10 - (t - t ** 2) * o12)
        return o10n.view(b, -1, h, w), o12n.view(b, -1, h, w)

    def forward(self, x):
        b, _, h, w = x.shape
        d1, d2, d3 = self.features(x)
        u = self.bottleneck_2(torch.cat((F.leaky_relu(self.uconv_1(d3), 0.2, True), d2), 1))
        u = self.bottleneck_3(torch.cat((F.leaky_relu(self.uconv_2(u), 0.2, True), d1), 1))
        out = self.conv_out_0(F.relu(self.uconv_3(u)))
        s, e = out[:, :2], out[:, 2:]
        s0, e0 = self.quad_traj(s, e)
        zeros = torch.zeros(b, 2, h, w, device=x.device, dtype=out.dtype)
        return torch.cat((s, s0, zeros, e0, e), 1)
