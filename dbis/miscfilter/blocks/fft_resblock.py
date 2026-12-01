"""ResBlock_do_fft_bench of MISCFilter (models/layers.py): two 3x3 convs + a frequency branch (rfft2 -> 1x1 convs on
real and imaginary parts -> irfft2), plus the identity.

irfft2: the spectrum after the 1x1 convs is not Hermitian (large imaginary parts in the DC and Nyquist columns). CPU
pocketfft drops them, cuFFT's C2R leaves the result undefined (and differs between batch sizes). irfft2_herm computes
what the CPU computes on any device: C2C along H, then C2R along W with those imaginary parts set to 0 (the benchmark's
fix2311 path "herm", nb_special.py irfft2_herm)."""
import torch
import torch.nn as nn

from .conv import BasicConv


def irfft2_herm(y, s):
    H, W = s
    t = torch.fft.ifft(y, n=H, dim=-2)[..., : W // 2 + 1]
    r = torch.view_as_real(t).clone()
    r[..., 0, 1] = 0
    if W % 2 == 0:
        r[..., W // 2, 1] = 0
    return torch.fft.irfft(torch.view_as_complex(r), n=W, dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(BasicConv(c, c, 3, relu=True), BasicConv(c, c, 3, relu=False))
        self.main_fft = nn.Sequential(BasicConv(2 * c, 2 * c, 1, relu=True), BasicConv(2 * c, 2 * c, 1, relu=False))

    def forward(self, x):
        H, W = x.shape[-2:]
        dt = x.dtype
        y = torch.fft.rfft2(x.float())                 # FFT in float32 (cuFFT half needs powers of 2)
        y = self.main_fft(torch.cat([y.real, y.imag], 1).to(dt))
        yr, yi = torch.chunk(y.float(), 2, 1)
        y = irfft2_herm(torch.complex(yr, yi), (H, W)).to(dt)
        return self.main(x) + x + y
