"""Building blocks of FMIMO-UNet (the authors' basicsr/models/archs/arch_util.py and FMIMOUNet_arch.py): BasicConv,
the Res-FFT-ReLU block (ResFourier_complex), EBlock / DBlock stacks, AFF, SCM and FAM. Names of the modules and
parameters are the authors', so their state dict loads unchanged."""
import torch
import torch.nn as nn


class BasicConv(nn.Module):
    """Conv2d (or ConvTranspose2d), no bias, optional ReLU, wrapped in .main as the authors do."""

    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=False, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2 - 1,
                                         stride=stride, bias=bias)]
        else:
            layers = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2, stride=stride,
                                bias=bias)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ConvBench(nn.Module):
    """conv3x3 - ReLU - conv3x3 (the authors' conv_bench)."""

    def __init__(self, n_feat, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(n_feat, n_feat, kernel_size, 1, kernel_size // 2, bias=False)
        self.conv2 = nn.Conv2d(n_feat, n_feat, kernel_size, 1, kernel_size // 2, bias=False)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.conv2(self.act(self.conv1(x)))


class FFTBench(nn.Module):
    """The FFT branch (the authors' fft_bench_complex_mlp, dw 1, no bias, no window): rfft2, a complex channel matmul,
    ReLU on the real and imaginary parts, a second complex matmul, irfft2 (norm "backward")."""

    def __init__(self, dim, norm="backward"):
        super().__init__()
        self.complex_weight1_real = nn.Parameter(torch.empty(dim, dim))
        self.complex_weight1_imag = nn.Parameter(torch.empty(dim, dim))
        self.complex_weight2_real = nn.Parameter(torch.empty(dim, dim))
        self.complex_weight2_imag = nn.Parameter(torch.empty(dim, dim))
        self.act_fft = nn.ReLU()
        self.norm = norm

    def forward(self, x):
        h, w = x.shape[-2:]
        y = torch.fft.rfft2(x, norm=self.norm).permute(0, 2, 3, 1)          # b h w c
        y = y @ torch.complex(self.complex_weight1_real, self.complex_weight1_imag)
        y = torch.complex(self.act_fft(y.real), self.act_fft(y.imag))
        y = y @ torch.complex(self.complex_weight2_real, self.complex_weight2_imag)
        return torch.fft.irfft2(y.permute(0, 3, 1, 2), s=(h, w), norm=self.norm)


class ResFourier(nn.Module):
    """Res-FFT-ReLU block (the authors' ResFourier_complex): x + conv branch + FFT branch."""

    def __init__(self, n_feat):
        super().__init__()
        self.main = ConvBench(n_feat)
        self.main_fft = FFTBench(n_feat)

    def forward(self, x):
        return self.main(x) + self.main_fft(x) + x


class ResStack(nn.Module):
    """EBlock / DBlock: num_res Res-FFT-ReLU blocks in .layers."""

    def __init__(self, channel, num_res):
        super().__init__()
        self.layers = nn.Sequential(*[ResFourier(channel) for _ in range(num_res)])

    def forward(self, x):
        return self.layers(x)


class AFF(nn.Module):
    """Asymmetric feature fusion: concat of three scales, 1x1 conv + ReLU, 3x3 conv."""

    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.Sequential(BasicConv(in_channel, out_channel, 1, 1, relu=True),
                                  BasicConv(out_channel, out_channel, 3, 1, relu=False))

    def forward(self, x1, x2, x4):
        return self.conv(torch.cat([x1, x2, x4], dim=1))


class SCM(nn.Module):
    """Shallow convolution module: features of the downscaled input image."""

    def __init__(self, out_plane, inchannel=3):
        super().__init__()
        self.main = nn.Sequential(
            BasicConv(inchannel, out_plane // 4, 3, 1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, 1, 1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, 3, 1, relu=True),
            BasicConv(out_plane // 2, out_plane - inchannel, 1, 1, relu=True))
        self.conv = BasicConv(out_plane, out_plane, 1, 1, relu=False)

    def forward(self, x):
        return self.conv(torch.cat([x, self.main(x)], dim=1))


class FAM(nn.Module):
    """Feature attention module: x1 + conv(x1 * x2)."""

    def __init__(self, channel):
        super().__init__()
        self.merge = BasicConv(channel, channel, 3, 1, relu=False)

    def forward(self, x1, x2):
        return x1 + self.merge(x1 * x2)
