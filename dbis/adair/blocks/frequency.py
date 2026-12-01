"""The frequency parts of AdaIR: the adaptive frequency learning block (FreModule, AFLB) with its frequency mining
(an FFT low/high split with a learned box mask) and the frequency modulation module (FreRefine, FMoM)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import channel_attention


class Chanel_Cross_Attention(nn.Module):
    """Channel cross attention: queries from x, keys and values from y (authors' spelling kept for the weights)."""

    def __init__(self, dim, num_head, bias):
        super().__init__()
        self.num_head = num_head
        self.temperature = nn.Parameter(torch.ones(num_head, 1, 1))
        self.q = nn.Conv2d(dim, dim, 1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim * 2, 1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x, y):
        q = self.q_dwconv(self.q(x))
        k, v = self.kv_dwconv(self.kv(y)).chunk(2, dim=1)
        return self.project_out(channel_attention(q, k, v, self.num_head, self.temperature))


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x):
        s = torch.cat((torch.max(x, 1, keepdim=True)[0], torch.mean(x, 1, keepdim=True)), dim=1)
        return torch.sigmoid(self.spatial(s))


class ChannelGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.max = nn.AdaptiveMaxPool2d((1, 1))
        self.mlp = nn.Sequential(nn.Conv2d(dim, dim // 16, 1, bias=False), nn.ReLU(),
                                 nn.Conv2d(dim // 16, dim, 1, bias=False))

    def forward(self, x):
        return torch.sigmoid(self.mlp(self.avg(x)) + self.mlp(self.max(x)))


class FreRefine(nn.Module):
    """FMoM: the high band gates the low one spatially, the low band gates the high one per channel."""

    def __init__(self, dim):
        super().__init__()
        self.SpatialGate = SpatialGate()
        self.ChannelGate = ChannelGate(dim)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, low, high):
        spatial_weight = self.SpatialGate(high)
        channel_weight = self.ChannelGate(low)
        return self.proj(low * spatial_weight + high * channel_weight)


class FreModule(nn.Module):
    """AFLB: the input frame, resized to the feature map, split into low and high frequencies; each band attends to
    the decoder features, the bands are modulated together and the result attends back; out*para1 + y*para2.
    conv, score_gen: unused in the authors' forward, kept so that the checkpoint loads strictly."""

    def __init__(self, dim, num_heads, bias, in_dim=3):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, dim, 3, padding=1, bias=False)
        self.conv1 = nn.Conv2d(in_dim, dim, 3, padding=1, bias=False)
        self.score_gen = nn.Conv2d(2, 2, 7, padding=3)
        self.para1 = nn.Parameter(torch.zeros(dim, 1, 1))
        self.para2 = nn.Parameter(torch.ones(dim, 1, 1))
        self.channel_cross_l = Chanel_Cross_Attention(dim, num_heads, bias)
        self.channel_cross_h = Chanel_Cross_Attention(dim, num_heads, bias)
        self.channel_cross_agg = Chanel_Cross_Attention(dim, num_heads, bias)
        self.frequency_refine = FreRefine(dim)
        self.rate_conv = nn.Sequential(nn.Conv2d(dim, dim // 8, 1, bias=False), nn.GELU(),
                                       nn.Conv2d(dim // 8, 2, 1, bias=False))

    def forward(self, x, y):
        x = F.interpolate(x, y.shape[-2:], mode="bilinear")
        high, low = self.fft(x)
        high = self.channel_cross_l(high, y)
        low = self.channel_cross_h(low, y)
        out = self.channel_cross_agg(y, self.frequency_refine(low, high))
        return out * self.para1 + y * self.para2

    def fft(self, x, n=128):
        """High and low bands: a centred box of half size (h // n, w // n) * sigmoid(rate) keeps the low band."""
        x = self.conv1(x)
        h, w = x.shape[-2:]
        threshold = self.rate_conv(F.adaptive_avg_pool2d(x, 1)).sigmoid()
        mask = torch.zeros_like(x)
        for i in range(x.shape[0]):
            h_ = int((h // n * threshold[i, 0]).int())
            w_ = int((w // n * threshold[i, 1]).int())
            mask[i, :, h // 2 - h_:h // 2 + h_, w // 2 - w_:w // 2 + w_] = 1
        sh = (int(h / 2), int(w / 2))
        fft = torch.roll(torch.fft.fft2(x, norm="forward", dim=(-2, -1)), shifts=sh, dims=(2, 3))
        unshift = lambda t: torch.roll(t, shifts=(-sh[0], -sh[1]), dims=(2, 3))  # noqa: E731
        high = torch.fft.ifft2(unshift(fft * (1 - mask)), norm="forward", dim=(-2, -1)).abs()
        low = torch.fft.ifft2(unshift(fft * mask), norm="forward", dim=(-2, -1)).abs()
        return high, low
