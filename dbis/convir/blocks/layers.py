"""The layers of ConvIR (Motion_Deblurring/models/layers.py of the authors): BasicConv, ResBlock and the multi-scale
dynamic filter of the last ResBlock of every stage (DeepPoolLayer -> MultiShapeKernel -> dynamic_filter +
cubic_attention / spatial_strip_att). Module and parameter names are the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, relu=True, transpose=False):
        super().__init__()
        if transpose:
            conv = nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2 - 1,
                                      stride=stride, bias=bias)
        else:
            conv = nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)
        self.main = nn.Sequential(conv, nn.GELU()) if relu else nn.Sequential(conv)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    """conv-GELU, [DeepPoolLayer if filter], conv, plus the input."""

    def __init__(self, in_channel, out_channel, filter=False):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(in_channel, out_channel, 3, 1, relu=True),
            DeepPoolLayer(in_channel, out_channel) if filter else nn.Identity(),
            BasicConv(out_channel, out_channel, 3, 1, relu=False))

    def forward(self, x):
        return self.main(x) + x


class DeepPoolLayer(nn.Module):
    """Pools 8, 4, 2 (coarse to fine, each level adds the upsampled previous one), a dynamic filter with dilation
    7, 9, 11 at each, all summed at full size (bilinear, align_corners), GELU, conv."""

    def __init__(self, k, k_out):
        super().__init__()
        self.pools_sizes = [8, 4, 2]
        dilation = [7, 9, 11]
        self.pools = nn.ModuleList([nn.AvgPool2d(kernel_size=i, stride=i) for i in self.pools_sizes])
        self.convs = nn.ModuleList([nn.Conv2d(k, k, 3, 1, 1, bias=False) for _ in self.pools_sizes])
        self.dynas = nn.ModuleList([MultiShapeKernel(k, 3, d) for d in dilation])
        self.relu = nn.GELU()
        self.conv_sum = nn.Conv2d(k, k_out, 3, 1, 1, bias=False)

    def forward(self, x):
        size = x.shape[2:]
        resl = x
        y_up = None
        for i in range(len(self.pools_sizes)):
            p = self.pools[i](x)
            y = self.dynas[i](self.convs[i](p if i == 0 else p + y_up))
            resl = torch.add(resl, F.interpolate(y, size, mode="bilinear", align_corners=True))
            if i != len(self.pools_sizes) - 1:
                y_up = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=True)
        return self.conv_sum(self.relu(resl))


class dynamic_filter(nn.Module):  # noqa: N801  (the authors' name, kept for the weights)
    """A k x k (dilated, reflect-padded) filter per group, predicted from the global mean (1x1 conv, BN, tanh),
    split into a low part (minus the mean, scaled) and the identity high part."""

    def __init__(self, inchannels, kernel_size=3, dilation=1, group=8):
        super().__init__()
        self.kernel_size, self.group, self.dilation = kernel_size, group, dilation
        self.conv = nn.Conv2d(inchannels, group * kernel_size ** 2, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Tanh()
        self.lamb_l = nn.Parameter(torch.zeros(inchannels))
        self.lamb_h = nn.Parameter(torch.zeros(inchannels))
        self.pad = nn.ReflectionPad2d(dilation * (kernel_size - 1) // 2)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.inside_all = nn.Parameter(torch.zeros(inchannels, 1, 1))

    def forward(self, x):
        identity_input = x
        low_filter = self.bn(self.conv(self.ap(x)))
        n, c, h, w = x.shape
        k2 = self.kernel_size ** 2
        x = F.unfold(self.pad(x), kernel_size=self.kernel_size, dilation=self.dilation).reshape(
            n, self.group, c // self.group, k2, h * w)
        n, c1, p, q = low_filter.shape
        low_filter = self.act(low_filter.reshape(n, c1 // k2, k2, p * q).unsqueeze(2))
        low_part = torch.sum(x * low_filter, dim=3).reshape(n, c, h, w)
        out_low = low_part * (self.inside_all + 1.) - self.inside_all * self.gap(identity_input)
        out_low = out_low * self.lamb_l[None, :, None, None]
        out_high = identity_input * (self.lamb_h[None, :, None, None] + 1.)
        return out_low + out_high


class spatial_strip_att(nn.Module):  # noqa: N801
    """The same idea along one axis: a 1 x k (H=True) or k x 1 strip filter per group, the mean over that axis."""

    def __init__(self, dim, kernel=3, dilation=1, group=2, H=True):  # noqa: N803
        super().__init__()
        self.k, self.dilation, self.group = kernel, dilation, group
        pad = dilation * (kernel - 1) // 2
        self.kernel = (1, kernel) if H else (kernel, 1)
        self.pad = nn.ReflectionPad2d((pad, pad, 0, 0)) if H else nn.ReflectionPad2d((0, 0, pad, pad))
        self.conv = nn.Conv2d(dim, group * kernel, kernel_size=1, stride=1, bias=False)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.filter_act = nn.Tanh()
        self.inside_all = nn.Parameter(torch.zeros(dim, 1, 1))
        self.lamb_l = nn.Parameter(torch.zeros(dim))
        self.lamb_h = nn.Parameter(torch.zeros(dim))
        self.gap = nn.AdaptiveAvgPool2d((None, 1) if H else (1, None))

    def forward(self, x):
        identity_input = x
        filt = self.conv(self.ap(x))
        n, c, h, w = x.shape
        x = F.unfold(self.pad(x), kernel_size=self.kernel, dilation=self.dilation).reshape(
            n, self.group, c // self.group, self.k, h * w)
        n, c1, p, q = filt.shape
        filt = self.filter_act(filt.reshape(n, c1 // self.k, self.k, p * q).unsqueeze(2))
        out = torch.sum(x * filt, dim=3).reshape(n, c, h, w)
        out_low = out * (self.inside_all + 1.) - self.inside_all * self.gap(identity_input)
        out_low = out_low * self.lamb_l[None, :, None, None]
        out_high = identity_input * (self.lamb_h[None, :, None, None] + 1.)
        return out_low + out_high


class cubic_attention(nn.Module):  # noqa: N801
    def __init__(self, dim, group, dilation, kernel):
        super().__init__()
        self.H_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel)
        self.W_spatial_att = spatial_strip_att(dim, dilation=dilation, group=group, kernel=kernel, H=False)
        self.gamma = nn.Parameter(torch.zeros(dim, 1, 1))
        self.beta = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x):
        return self.gamma * self.W_spatial_att(self.H_spatial_att(x)) + x * self.beta


class MultiShapeKernel(nn.Module):
    def __init__(self, dim, kernel_size=3, dilation=1, group=8):
        super().__init__()
        self.square_att = dynamic_filter(inchannels=dim, dilation=dilation, group=group, kernel_size=kernel_size)
        self.strip_att = cubic_attention(dim, group=group, dilation=dilation, kernel=kernel_size)

    def forward(self, x):
        return self.strip_att(x) + self.square_att(x)
