"""dbisf parts of DeepRFT: the Res FFT-Conv block with an orthonormal FFT (float16 convs and 1x1 spectral layers,
float32 FFTs), the stage of such blocks, and AFF with its 1x1 conv applied before the upsampling.

Why each is the same function as the dbis block (up to float rounding):
- The spectral branch (1x1 conv, ReLU, 1x1 conv, all without bias) is positively homogeneous of degree 1, so
  irfft2_backward(f(rfft2_backward(x))) = irfft2_ortho(f(rfft2_ortho(x))): the orthonormal FFT only rescales the spectrum
  by 1/sqrt(HW) on the way in and back on the way out. Its values then have the size of the features (Parseval), which
  float16 holds; the unnormalised spectrum of the authors overflows float16 (the benchmark's fp16 modes give NaN).
- The 1x1 convs of the spectral branch are matmuls with the authors' [2C, 2C] kernels on the [B, 2C, H (W/2+1)] map.
- AFF: the nearest-neighbour up- and downsampling of MIMO-UNet picks pixels, so it commutes with a 1x1 conv: the conv
  of the 224-channel full-resolution concat is the sum of three convs, each at its own scale, upsampled.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import spec_triton as ST
from .conv import BasicConv


class FastResFFTBlock(nn.Module):
    """x [B, C, H, W] (float16) -> main(x) + x + spectral(x); the FFTs in float32 on NCHW maps (cuFFT is 3 to 4 times
    slower on channels_last maps), the spectral 1x1 convs as matmuls [2C, 2C] @ [B, 2C, H (W/2+1)] in float16."""

    def __init__(self, c):
        super().__init__()
        self.main = nn.Sequential(BasicConv(c, c, 3, relu=True), BasicConv(c, c, 3, relu=False))
        self.fft1 = nn.Parameter(torch.empty(2 * c, 2 * c))        # [out, in] of the authors' main_fft.0 (re, im order)
        self.fft2 = nn.Parameter(torch.empty(2 * c, 2 * c))        # main_fft.1

    use_triton = True             # the two 1x1 convs + ReLU as one Triton kernel (spec_triton.py) for float16 weights
    cpu_c2r = False               # set per block by DeepRFT(fast=True, win=...): see c2r()

    def c2r(self, y, H, W, norm):
        """irfft2(y, s=(H, W)). The learned half-spectrum is not Hermitian-consistent, so the inverse is outside
        cuFFT's contract: on CUDA, 256x256 and 128x128 (the sizes of the window preset) give other outputs than the
        CPU (2-8 % of the range; the leaderboard's _win rows are the CPU-consistent run fix2311, BL_IRFFT_HERM=1 of
        eval/adapters/bl_irfft.py); whole-frame sizes agree. cpu_c2r=True computes the CPU's decomposition: C2C along
        H, the imaginary parts of the DC and (even W) Nyquist bins set to 0, 1-D C2R along W."""
        if not self.cpu_c2r:
            return torch.fft.irfft2(y, s=(H, W), norm=norm)
        z = torch.fft.ifft(y, dim=-2, norm=norm)
        keep = torch.ones(z.shape[-1], device=z.device)
        keep[0] = 0
        if W % 2 == 0:
            keep[W // 2] = 0
        z = torch.complex(z.real, z.imag * keep)
        return torch.fft.irfft(z, n=W, dim=-1, norm=norm)

    def spectral(self, x):
        H, W = x.shape[-2:]
        xf = x.float().contiguous()               # NCHW for cuFFT (inductor may hand channels_last maps)
        if self.use_triton and self.fft1.dtype == torch.float16 and ST.available(x):
            y = torch.fft.rfft2(xf)                                                    # unnormalised
            B, C = y.shape[:2]
            v = ST.spec_mlp(torch.view_as_real(y).view(B, C, -1, 2), self.fft1, self.fft2, (H * W) ** -0.5)
            return self.c2r(torch.view_as_complex(v.view(*y.shape, 2)), H, W, "forward")
        y = torch.fft.rfft2(xf, norm="ortho")                                          # [B, C, H, W/2+1]
        v = torch.cat([y.real, y.imag], 1).to(self.fft1.dtype).flatten(2)            # [B, 2C, N]
        v = torch.matmul(self.fft2, F.relu(torch.matmul(self.fft1, v)))
        yr, yi = v.float().unflatten(2, y.shape[-2:]).chunk(2, 1)
        return self.c2r(torch.complex(yr, yi), H, W, "ortho")

    def forward(self, x):
        z = self.main(x)
        return z + x + self.spectral(x).to(z.dtype)


class FastStage(nn.Module):
    def __init__(self, c, num_res):
        super().__init__()
        self.layers = nn.Sequential(*[FastResFFTBlock(c) for _ in range(num_res)])

    def forward(self, x):
        return self.layers(x)


def up(x, f):
    """Nearest upsampling by an integer factor (F.interpolate(scale_factor=f) of the authors, for f = 2 and 4)."""
    return F.interpolate(x, scale_factor=f)


class FastAFF(nn.Module):
    """AFF with the first 1x1 conv split by input: conv(cat(a, up(b), up(c))) = conv_a(a) + up(conv_b(b)) + up(conv_c(c)).
    level 0: inputs res1 (1/1), res2 (1/2), z (1/4) at 1/1; level 1: res1 (1/1, downsampled), res2 (1/2), z (1/4) at
    1/2. w1a, w1b, w1c: the authors' kernel [cout, 7c, 1, 1] split by its input channels (c, 2c, 4c)."""

    def __init__(self, c, cout, level):
        super().__init__()
        self.level = level
        self.w1a = nn.Parameter(torch.empty(cout, c, 1, 1))
        self.w1b = nn.Parameter(torch.empty(cout, 2 * c, 1, 1))
        self.w1c = nn.Parameter(torch.empty(cout, 4 * c, 1, 1))
        self.conv2 = BasicConv(cout, cout, 3, relu=False)

    def forward(self, res1, res2, z):
        wa, wb, wc = self.w1a, self.w1b, self.w1c
        if self.level == 0:
            t = F.conv2d(res1, wa) + up(F.conv2d(res2, wb), 2) + up(F.conv2d(z, wc), 4)
        else:
            t = F.conv2d(F.interpolate(res1, scale_factor=0.5), wa) + F.conv2d(res2, wb) + up(F.conv2d(z, wc), 2)
        return self.conv2(F.relu(t))
