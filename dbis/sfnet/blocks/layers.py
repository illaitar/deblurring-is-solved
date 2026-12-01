"""The building blocks of SFNet (the authors' Motion_deblurring/models/layers.py), in plain PyTorch with the authors'
module and weight names. `tlc` replaces the authors' mode tuple: False = mode ("train", ...) (global pooling),
True = mode ("test", "GOPRO") (the local window mean AvgPool2d(base_size=80) of TLC, Chu et al. ECCV 2022)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_SIZE = 256        # the authors' train_size (1, 3, 256, 256)


class WindowMean(nn.Module):
    """The authors' AvgPool2d(base_size, fast_imp=False, auto_pad=True): a box mean of kernel h * base // 256 by
    w * base // 256 (valid positions, then replicate-padded back to h x w). The authors fix the kernel at the first call;
    here it is computed per call, which is the same for inputs of one size."""

    def __init__(self, base_size=80):
        super().__init__()
        self.base_size = base_size

    def forward(self, x):
        n, c, h, w = x.shape
        k1 = min(h, h * self.base_size // TRAIN_SIZE)
        k2 = min(w, w * self.base_size // TRAIN_SIZE)
        s = x.cumsum(dim=-1).cumsum(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        s1, s2, s3, s4 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:], s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
        out = (s4 + s1 - s2 - s3) / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


def pool(tlc):
    return WindowMean(80) if tlc else nn.AdaptiveAvgPool2d((1, 1))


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


class Gap(nn.Module):
    """Global (or windowed) mean split: mean * fscale_d + (x - mean) * (fscale_h + 1)."""

    def __init__(self, in_channel, tlc):
        super().__init__()
        self.fscale_d = nn.Parameter(torch.zeros(in_channel))
        self.fscale_h = nn.Parameter(torch.zeros(in_channel))
        self.gap = pool(tlc)

    def forward(self, x):
        x_d = self.gap(x)
        x_h = (x - x_d) * (self.fscale_h[None, :, None, None] + 1.)
        x_d = x_d * self.fscale_d[None, :, None, None]
        return x_d + x_h


class Patch_ap(nn.Module):
    """The same split on 2 x 2 patches (the four quadrants of the map stacked as channels, as the authors' rearrange)."""

    def __init__(self, tlc, inchannel, patch_size):
        super().__init__()
        self.ap = pool(tlc)
        self.patch_size = patch_size
        self.channel = inchannel * patch_size ** 2
        self.h = nn.Parameter(torch.zeros(self.channel))
        self.l = nn.Parameter(torch.zeros(self.channel))

    def forward(self, x):
        b, c, hh, ww = x.shape
        p = self.patch_size
        h1, w1 = hh // p, ww // p
        px = x.reshape(b, c, p, h1, p, w1).permute(0, 1, 2, 4, 3, 5).reshape(b, c * p * p, h1, w1)
        low = self.ap(px)
        high = (px - low) * self.h[None, :, None, None]
        out = high + low * self.l[None, :, None, None]
        return out.reshape(b, c, p, p, h1, w1).permute(0, 1, 2, 4, 3, 5).reshape(b, c, hh, ww)


class SFconv(nn.Module):
    def __init__(self, features, tlc, M=2, r=2, L=32):
        super().__init__()
        d = max(int(features / r), L)
        self.features = features
        self.fc = nn.Conv2d(features, d, 1, 1, 0)
        self.fcs = nn.ModuleList([nn.Conv2d(d, features, 1, 1, 0) for _ in range(M)])
        self.softmax = nn.Softmax(dim=1)
        self.out = nn.Conv2d(features, features, 1, 1, 0)
        self.gap = pool(tlc)

    def forward(self, low, high):
        fea_z = self.fc(self.gap(low + high))
        att = self.softmax(torch.cat([self.fcs[0](fea_z), self.fcs[1](fea_z)], dim=1))
        high_att, low_att = torch.chunk(att, 2, dim=1)
        return self.out(high * high_att + low * low_att)


class dynamic_filter(nn.Module):
    """Frequency split by a predicted low-pass kernel (softmax over k x k taps, `group` kernels per frame); its kernel
    prediction always uses the global mean (nn.AdaptiveAvgPool2d), also in the authors' test mode."""

    def __init__(self, inchannels, tlc, kernel_size=3, group=8):
        super().__init__()
        self.kernel_size = kernel_size
        self.group = group
        self.lamb_l = nn.Parameter(torch.zeros(inchannels))       # unused by the authors' forward, kept for the weights
        self.lamb_h = nn.Parameter(torch.zeros(inchannels))
        self.conv = nn.Conv2d(inchannels, group * kernel_size ** 2, kernel_size=1, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Softmax(dim=-2)
        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.ap = nn.AdaptiveAvgPool2d((1, 1))
        self.modulate = SFconv(inchannels, tlc)

    def forward(self, x):
        k = self.kernel_size
        low_filter = self.bn(self.conv(self.ap(x)))
        n, c, h, w = x.shape
        xu = F.unfold(self.pad(x), kernel_size=k).reshape(n, self.group, c // self.group, k * k, h * w)
        n, c1, p, q = low_filter.shape
        low_filter = self.act(low_filter.reshape(n, c1 // (k * k), k * k, p * q).unsqueeze(2))
        low_part = torch.sum(xu * low_filter, dim=3).reshape(n, c, h, w)
        return self.modulate(low_part, x - low_part)


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, tlc, filter=False):
        super().__init__()
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True)
        self.conv2 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        self.filter = filter
        self.dyna = dynamic_filter(in_channel // 2, tlc) if filter else nn.Identity()
        self.dyna_2 = dynamic_filter(in_channel // 2, tlc, kernel_size=5) if filter else nn.Identity()
        self.localap = Patch_ap(tlc, in_channel // 2, patch_size=2)
        self.global_ap = Gap(in_channel // 2, tlc)

    def forward(self, x):
        out = self.conv1(x)
        if self.filter:
            k3, k5 = torch.chunk(out, 2, dim=1)
            out = torch.cat((self.dyna(k3), self.dyna_2(k5)), dim=1)
        non_local, local = torch.chunk(out, 2, dim=1)
        out = torch.cat((self.global_ap(non_local), self.localap(local)), dim=1)
        return self.conv2(out) + x
