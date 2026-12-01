"""The small layers of Shift-Net+ (basicsr/models/archs/gshift_deblur1.py of the authors): layer norm, channel
attention, the CAB residual block, the gated blocks CAB1 / CAB2, the re-parameterisable depthwise convs, up- and
down-sampling. Module and attribute names are the authors' (they are the weight names)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias, stride=stride)


class LayerNorm2d(nn.Module):
    """Layer norm over channels; the authors' LayerNormFunction.forward in the same order of operations."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        c = x.shape[1]
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, c, 1, 1) * y + self.bias.view(1, c, 1, 1)


class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
                                     nn.ReLU(inplace=True),
                                     nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias), nn.Sigmoid())

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class CAB(nn.Module):
    """Channel attention block: conv, act, conv, channel attention, + x."""

    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super().__init__()
        self.CA = CALayer(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(conv(n_feat, n_feat, kernel_size, bias=bias), act,
                                  conv(n_feat, n_feat, kernel_size, bias=bias))

    def forward(self, x):
        res = self.CA(self.body(x))
        res += x
        return res


class RepConv(nn.Module):
    def __init__(self, n_feat, kernel_size, bias):
        super().__init__()
        self.conv_1 = nn.Conv2d(n_feat, n_feat, kernel_size, bias=bias, padding=kernel_size // 2, groups=n_feat // 8)
        self.conv_2 = nn.Conv2d(n_feat, n_feat, 3, bias=bias, padding=1, groups=n_feat // 8)

    def forward(self, x):
        return self.conv_1(x) + self.conv_2(x) + x


class RepConv2(nn.Module):
    def __init__(self, n_feat, kernel_size, bias):
        super().__init__()
        self.conv_2 = nn.Conv2d(n_feat, n_feat, 3, bias=bias, padding=1, groups=n_feat)

    def forward(self, x):
        return self.conv_2(x) + x


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SimpleGate2(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * torch.sigmoid(x2)


def _gated_body(n_in, n_feat, kernel_size, reduction, bias):
    return nn.Sequential(conv(n_in, n_feat * 2, 1, bias=bias), RepConv2(n_feat * 2, kernel_size, bias), SimpleGate(),
                         RepConv(n_feat, kernel_size, bias), conv(n_feat, 2 * n_feat, 1, bias=bias), SimpleGate2(),
                         CALayer(n_feat, reduction, bias=bias), conv(n_feat, n_feat, 1, bias=bias))


class CAB1(nn.Module):
    """Gated block: x + beta * body(norm(x))."""

    def __init__(self, n_feat, kernel_size, reduction, bias, act=None):
        super().__init__()
        self.norm = LayerNorm2d(n_feat)
        self.body = _gated_body(n_feat, n_feat, kernel_size, reduction, bias)
        self.beta = nn.Parameter(torch.zeros((1, n_feat, 1, 1)))

    def forward(self, x):
        return x + self.body(self.norm(x)) * self.beta


class CAB2(nn.Module):
    """Gated block with extra input channels (the shifted ones): their depthwise conv, then the body on
    [shortcut, shifted]; shortcut + beta * body."""

    def __init__(self, n_feat, kernel_size, reduction, bias, act=None, add_channel=0):
        super().__init__()
        self.n_feat, self.add_channel = n_feat, add_channel
        self.conv1 = nn.Conv2d(add_channel, add_channel, 3, bias=bias, padding=1, groups=add_channel)
        self.norm = LayerNorm2d(add_channel + n_feat)
        self.body = _gated_body(n_feat + add_channel, n_feat, kernel_size, reduction, bias)
        self.beta = nn.Parameter(torch.zeros((1, n_feat, 1, 1)))

    def forward(self, x_input):
        shortcut, hw = x_input[:, 0:self.n_feat], x_input[:, self.n_feat:]
        res = self.body(self.norm(torch.cat((shortcut, self.conv1(hw)), dim=1)))
        return shortcut + res * self.beta


class PixelShufflePack(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor, upsample_kernel):
        super().__init__()
        self.scale_factor = scale_factor
        self.upsample_conv = nn.Conv2d(in_channels, out_channels * scale_factor * scale_factor, upsample_kernel,
                                       padding=(upsample_kernel - 1) // 2)

    def forward(self, x):
        return F.pixel_shuffle(self.upsample_conv(x), self.scale_factor)


class DownSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super().__init__()
        self.down = nn.Conv2d(in_channels, in_channels + s_factor, kernel_size=3, stride=2, padding=1, bias=True)

    def forward(self, x):
        return self.down(x)


class SkipUpSample(nn.Module):
    def __init__(self, in_channels, s_factor):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                nn.Conv2d(in_channels + s_factor, in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x, y):
        return self.up(x) + y
