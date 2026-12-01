"""The temporal fusion of MVSSM at 1/2 resolution: AMDFF (components.py; GatePropagation, MultiScaleFusion with two
IDynamicDWConv of kpn_pixel.py and a depthwise branch, residual blocks) and the propagation that applies it frame by
frame. The released code names the block EDTFF but the checkpoints hold AMDFF (see __init__.py). The carried state of
the propagation is never updated in the released code: every frame is fused with a zero map (kept)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResBlock


def idynamic(x, weight, padding):
    """Per-pixel depthwise conv (the authors' CuPy kernel idynamic_forward_kernel, stride 1, zero padding, one group per
    channel): out[n, c, h, w] = sum over kh, kw (in that loop order) of weight[n, c, kh, kw, h, w] x[n, c, h-p+kh,
    w-p+kw]."""
    n, c, h, w = x.shape
    k = weight.shape[2]
    g = weight.shape[1]
    xp = F.pad(x, (padding,) * 4)
    out = None
    for kh in range(k):
        for kw in range(k):
            wt = weight[:, :, kh, kw]
            if g != c:
                wt = wt.repeat_interleave(c // g, dim=1)
            xs = xp[:, :, kh:kh + h, kw:kw + w]
            out = wt * xs if out is None else torch.addcmul(out, wt, xs)
    return out


class KResBlock(nn.Module):
    """basicsr/archs/blocks.py ResBlock (conv1 - LeakyReLU(0.1) - conv2 + x)."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, padding=1)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) + x


class IDynamicDWConv(nn.Module):
    """Kernels predicted from three pooled scales (Block2 is used twice and Blcok3 never, as released)."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.kernel_size, self.groups = kernel_size, channels
        self.avgpool = nn.AvgPool2d(2, 2)
        self.tokernel = nn.Conv2d(channels * 3, kernel_size ** 2 * channels, 1, 1, 0)
        self.Block1 = nn.Sequential(KResBlock(channels))
        self.Block2 = nn.Sequential(KResBlock(channels))
        self.Blcok3 = nn.Sequential(KResBlock(channels))

    def forward(self, x):
        x1 = self.Block1(self.avgpool(x))
        x2 = self.Block2(self.avgpool(x1))
        x3 = self.Block2(self.avgpool(x2))
        x1 = F.interpolate(x1, scale_factor=2, mode="bilinear")
        x2 = F.interpolate(x2, scale_factor=4, mode="bilinear")
        x3 = F.interpolate(x3, scale_factor=8, mode="bilinear")
        weight = self.tokernel(torch.cat((x1, x2, x3), dim=1))
        b, _, h, w = weight.shape
        weight = weight.view(b, self.groups, self.kernel_size, self.kernel_size, h, w)
        return idynamic(x, weight, (self.kernel_size - 1) // 2)


class GatePropagation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)     # stored, unused (conv1 gates both halves)

    def forward(self, x):
        x1, x2 = torch.chunk(x, 2, dim=1)
        return x1 * torch.sigmoid(self.conv1(x1)) + x2 * torch.sigmoid(self.conv1(x2))


class MultiScaleFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv_in = nn.Conv2d(channels, channels * 3, 1)
        self.conv_out = nn.Conv2d(channels * 3, channels, 1)
        self.DP1 = IDynamicDWConv(channels, 3)
        self.DP2 = IDynamicDWConv(channels, 5)
        self.DP3 = nn.Sequential(nn.Conv2d(channels, channels, 7, 1, 3, groups=channels),
                                 nn.LeakyReLU(negative_slope=0.1),
                                 nn.Conv2d(channels, channels, 7, 1, 3, groups=channels))
        self.atten = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels * 3, channels * 3, 1), nn.Sigmoid())

    def forward(self, x):
        x = self.conv_in(x)
        w = self.atten(x)
        x1, x2, x3 = torch.chunk(x, 3, dim=1)
        x = torch.cat((self.DP1(x1), self.DP2(x2), self.DP3(x3)), dim=1)
        return self.conv_out(x * w)


class AMDFF(nn.Module):
    def __init__(self, channels, blocks):
        super().__init__()
        self.conv1 = nn.Conv2d(channels * 2, channels * 2, 1)
        self.act = nn.LeakyReLU(negative_slope=0.1)
        self.conv2 = nn.Conv2d(channels * 2, channels * 2, 1)
        self.gate = GatePropagation(channels)
        self.DP = MultiScaleFusion(channels)
        self.reslayer = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])

    def forward(self, x1, x2):
        x = self.conv2(self.act(self.conv1(torch.cat((x1, x2), dim=1))))
        return self.reslayer(self.DP(self.gate(x)))


class Propagation(nn.Module):
    """ForwardPropagation / BackwardPropagation of the authors (attribute EDTFF holds the AMDFF block). With the zero
    state the order of the frames does not change the result, so both directions are this one class."""

    def __init__(self, channels, blocks):
        super().__init__()
        self.EDTFF = AMDFF(channels, blocks)

    def forward(self, x):
        B, T, C, H, W = x.shape
        feat = x.new_zeros((B, C, H, W))
        return torch.stack([self.EDTFF(x[:, t], feat) for t in range(T)], dim=1)
