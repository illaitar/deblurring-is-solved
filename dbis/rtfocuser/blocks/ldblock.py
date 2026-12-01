"""The blocks of RT-Focuser (Wu et al., 2025), with the authors' module names: conv_block, up_conv, the sharpening
residual (SN_Module + Residual), LD_Block, MLIA (multi-level aggregation with SE attention) and XFuse_Block."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _cbr(ci, co, k=3, bias=True):
    return [nn.Conv2d(ci, co, k, padding=k // 2, bias=bias), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]


class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.conv = nn.Sequential(*_cbr(ch_in, ch_out))

    def forward(self, x):
        return self.conv(x)


class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), *_cbr(ch_in, ch_out))

    def forward(self, x):
        return self.up(x)


class SN_Module(nn.Module):
    """Learnable per-channel 3x3 sharpening kernel (Laplacian at init) followed by BatchNorm."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.channels, self.padding = channels, kernel_size // 2
        self.kernel = nn.Parameter(torch.empty(channels, 1, kernel_size, kernel_size))
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        return self.bn(F.conv2d(x, self.kernel, padding=self.padding, groups=self.channels))


class Residual(nn.Module):
    def __init__(self, fn, ch_in):
        super().__init__()
        self.fn = fn
        self.denoiser = SN_Module(ch_in)

    def forward(self, x):
        return self.fn(x) + x + self.denoiser(x)


def _mlp(ci, co, mid):
    return [nn.Conv2d(ci, mid, 1), nn.GELU(), nn.BatchNorm2d(mid), nn.Conv2d(mid, co, 1), nn.GELU(), nn.BatchNorm2d(co)]


class LD_Block(nn.Module):
    """depth x (residual depthwise k x k conv + sharpening branch, then a 4x 1x1 MLP), then conv_block to ch_out."""

    def __init__(self, ch_in, ch_out, depth=1, k=3):
        super().__init__()
        self.block = nn.Sequential(*[nn.Sequential(
            Residual(nn.Sequential(nn.Conv2d(ch_in, ch_in, k, groups=ch_in, padding=k // 2), nn.GELU(),
                                   nn.BatchNorm2d(ch_in)), ch_in),
            *_mlp(ch_in, ch_in, 4 * ch_in)) for _ in range(depth)])
        self.up = conv_block(ch_in, ch_out)

    def forward(self, x):
        return self.up(self.block(x))


class MLIA(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.branches = nn.ModuleList([nn.Sequential(*_cbr(c, out_channels, 1, False)) for c in in_channels_list])
        self.fusion_conv = nn.Sequential(*_cbr(out_channels * len(in_channels_list), out_channels, 3, False))
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_channels, out_channels // 4, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, 1, bias=False), nn.Sigmoid())

    def forward(self, inputs):
        fused = self.fusion_conv(torch.cat([b(f) for f, b in zip(inputs, self.branches)], 1))
        return fused * self.channel_attention(fused)


class XFuse_Block(nn.Module):
    """Grouped 3x3 + MLP on the fused features, then the input image at this scale is concatenated, conv + MLP."""

    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(ch_in, ch_in, 3, padding=1, groups=2), nn.GELU(), nn.BatchNorm2d(ch_in),
                                  *_mlp(ch_in, ch_out, 4 * ch_out))
        self.conv2 = nn.Sequential(nn.Conv2d(ch_out + 3, ch_out, 3, padding=1), nn.GELU(), nn.BatchNorm2d(ch_out),
                                   *_mlp(ch_out, ch_out, 4 * ch_out))

    def forward(self, x, skip):
        return self.conv2(torch.cat((self.conv(x), skip), 1))
