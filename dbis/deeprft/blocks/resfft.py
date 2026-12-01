"""The Res FFT-Conv block (ResBlock_do_fft_bench_eval of the authors): a 3x3 conv branch, an identity and a branch of
two 1x1 convs on the real and imaginary parts of rfft2 of the features."""
import torch
import torch.nn as nn

from .conv import BasicConv


class ResFFTBlock(nn.Module):
    def __init__(self, c, norm="backward"):
        super().__init__()
        self.main = nn.Sequential(BasicConv(c, c, 3, relu=True), BasicConv(c, c, 3, relu=False))
        self.main_fft = nn.Sequential(BasicConv(2 * c, 2 * c, 1, relu=True), BasicConv(2 * c, 2 * c, 1, relu=False))
        self.norm = norm

    def forward(self, x):
        H, W = x.shape[-2:]
        y = torch.fft.rfft2(x, norm=self.norm)
        y = self.main_fft(torch.cat([y.real, y.imag], dim=1))
        yr, yi = torch.chunk(y, 2, dim=1)
        y = torch.fft.irfft2(torch.complex(yr, yi), s=(H, W), norm=self.norm)
        return self.main(x) + x + y


class Stage(nn.Module):
    """EBlock / DBlock of the authors: num_res ResFFTBlocks (weights under `layers`)."""

    def __init__(self, c, num_res):
        super().__init__()
        self.layers = nn.Sequential(*[ResFFTBlock(c) for _ in range(num_res)])

    def forward(self, x):
        return self.layers(x)
