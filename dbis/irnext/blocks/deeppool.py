"""DeepPoolLayer and its dynamic_filter (IRNeXt layers.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_SIZE = 256


def window_mean(x, base=120):
    """The authors' AvgPool2d(base_size=120) (TLC, non-fast path): box mean with kernel = size * base // 256, replicate
    padded back to the input size. The kernel follows the shape of every input (the authors cache it from the first)."""
    n, c, h, w = x.shape
    k1, k2 = min(h, h * base // TRAIN_SIZE), min(w, w * base // TRAIN_SIZE)
    s = F.pad(x.cumsum(dim=-1).cumsum(dim=-2), (1, 0, 1, 0))
    s1, s2, s3, s4 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:], s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
    out = (s4 + s1 - s2 - s3) / (k1 * k2)
    _h, _w = out.shape[2:]
    return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


class dynamic_filter(nn.Module):  # noqa: N801  (the authors' name)
    def __init__(self, inchannels, kernel_size=3, group=8):
        super().__init__()
        self.kernel_size, self.group = kernel_size, group
        self.conv = nn.Conv2d(inchannels, group * kernel_size ** 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(group * kernel_size ** 2)
        self.act = nn.Tanh()
        self.lamb_l = nn.Parameter(torch.zeros(inchannels))
        self.lamb_h = nn.Parameter(torch.zeros(inchannels))
        self.pad = nn.ReflectionPad2d(kernel_size // 2)
        self.inside_all = nn.Parameter(torch.zeros(inchannels, 1, 1))

    def forward(self, x):
        identity = x
        k2 = self.kernel_size ** 2
        low = self.bn(self.conv(F.adaptive_avg_pool2d(x, 1)))
        n, c, h, w = x.shape
        x = F.unfold(self.pad(x), kernel_size=self.kernel_size).reshape(n, self.group, c // self.group, k2, h * w)
        n, c1, p, q = low.shape
        low = self.act(low.reshape(n, c1 // k2, k2, p * q).unsqueeze(2))
        low_part = torch.sum(x * low, dim=3).reshape(n, c, h, w)
        out_low = low_part * (self.inside_all + 1.) - self.inside_all * window_mean(identity)
        out_low = out_low * self.lamb_l[None, :, None, None]
        out_high = identity * (self.lamb_h[None, :, None, None] + 1.)
        return out_low + out_high


class DeepPoolLayer(nn.Module):
    def __init__(self, k, k_out):
        super().__init__()
        self.pools_sizes = [8, 4, 2]
        self.pools = nn.ModuleList([nn.AvgPool2d(kernel_size=i, stride=i) for i in self.pools_sizes])
        self.convs = nn.ModuleList([nn.Conv2d(k, k, 3, 1, 1, bias=False) for _ in self.pools_sizes])
        self.dynas = nn.ModuleList([dynamic_filter(k, 3) for _ in self.pools_sizes])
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
