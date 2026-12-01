"""NAFBlock, the kernel-guided NAFBlock_kernel of UFPNet and the TLC window mean (authors' local_arch.AvgPool2d,
exact cumulative-sum version, replicate auto-pad)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .norm import LayerNorm2d


class WindowMean(nn.Module):
    """Channel-attention pooling: global mean (window None), or TLC: mean over a fixed window, global where the
    window covers the whole map."""

    def __init__(self, window=None):
        super().__init__()
        self.window = window

    def forward(self, x):
        k = self.window
        h, w = x.shape[-2:]
        if k is None or (k >= h and k >= w):
            return F.adaptive_avg_pool2d(x, 1)
        s = x.cumsum(dim=-1).cumsum_(dim=-2)
        s = F.pad(s, (1, 0, 1, 0))
        k1, k2 = min(h, k), min(w, k)
        s1, s2, s3, s4 = s[:, :, :-k1, :-k2], s[:, :, :-k1, k2:], s[:, :, k1:, :-k2], s[:, :, k1:, k2:]
        out = (s4 + s1 - s2 - s3) / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    def __init__(self, c, window=None):
        super().__init__()
        dw = 2 * c
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(WindowMean(window), nn.Conv2d(dw // 2, dw // 2, 1))
        self.sg = SimpleGate()
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def _body(self, inp, x):
        x = self.sg(self.conv2(self.conv1(self.norm1(x))))
        x = self.conv3(x * self.sca(x))
        y = inp + x * self.beta
        return y + self.conv5(self.sg(self.conv4(self.norm2(y)))) * self.gamma

    def forward(self, inp):
        return self._body(inp, inp)


class KernelAttention(nn.Module):
    def __init__(self, kernel_size, in_ch, out_ch):
        super().__init__()
        self.conv_1 = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GELU())
        self.conv_kernel = nn.Sequential(nn.Conv2d(kernel_size * kernel_size, out_ch, 3, padding=1), nn.GELU(),
                                         nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GELU())
        self.conv_2 = nn.Sequential(nn.Conv2d(out_ch * 2, out_ch, 3, padding=1), nn.Sigmoid())

    def forward(self, inp, kernel):
        x = self.conv_1(inp)
        att = self.conv_2(torch.cat([x, self.conv_kernel(kernel)], dim=1))
        return x * att + inp


class NAFBlockKernel(NAFBlock):
    """NAFBlock whose input is first modulated by the per-pixel blur kernel (authors' attribute name kept)."""

    def __init__(self, c, window=None, kernel_size=19):
        super().__init__(c, window)
        self.kernel_atttion = KernelAttention(kernel_size, c, c)

    def forward(self, inp, kernel):
        return self._body(inp, self.kernel_atttion(inp, kernel))
