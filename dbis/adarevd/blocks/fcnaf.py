"""FCNAFBlock of the reversible decoders: a NAFBlock with a frequency branch (1x1 'complex' convs on the rFFT of the
normalised input, authors' baseblock.fft_bench_complex_conv) added to both halves."""
import torch
import torch.nn as nn

from .nafblock import SimpleGate
from .norm import LayerNorm2d


class FFTConv(nn.Module):
    def __init__(self, dim, dw=2):
        super().__init__()
        hid = int(dim * dw)
        self.act_fft = nn.GELU()
        self.complex_conv1 = nn.Conv2d(dim * 2, hid * 2, 1)
        self.complex_conv2 = nn.Conv2d(hid * 2, dim * 2, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        y = torch.fft.rfft2(x, norm="backward")
        y = self.act_fft(self.complex_conv1(torch.cat([y.real, y.imag], dim=1)))
        y_real, y_imag = self.complex_conv2(y).chunk(2, dim=1)
        return torch.fft.irfft2(torch.complex(y_real, y_imag), s=(h, w), norm="backward")


class FCNAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        dw = 2 * c
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.sca = nn.Sequential(nn.Conv2d(dw // 2, dw // 2, 1))
        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.sg = SimpleGate()
        self.fft_block1 = FFTConv(c)
        self.fft_block2 = FFTConv(c)
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp):
        x_ = self.norm1(inp)
        x = self.sg(self.conv2(self.conv1(x_)))
        x = self.conv3(x * self.sca(self.avg(x)))
        x = x + self.fft_block1(x_)
        y = inp + x * self.beta
        x = self.norm2(y)
        x = self.fft_block2(x) + self.conv5(self.sg(self.conv4(x)))
        return y + x * self.gamma
