"""The HINet-style U-Net parts of MSDI-Net (basicsr/models/archs/msdi_arch.py): UNetConvBlock (half instance norm),
UNetUpBlock and the supervised attention module SAM between the two stages."""
import torch
import torch.nn as nn


class UNetConvBlock(nn.Module):
    """conv3x3 -> (HIN: instance norm on the first half of the channels) -> LeakyReLU -> conv1x1 (conv_3) -> LeakyReLU
    -> conv3x3 (conv_2) -> LeakyReLU, plus a 1x1 identity; optional cross-stage fusion (csff) and a 4x4/2 down conv.
    conv_4 is in the authors' weights but unused in their forward; it is kept so the names match."""

    def __init__(self, in_size, out_size, downsample, relu_slope, use_csff=False, use_HIN=False):
        super().__init__()
        self.identity = nn.Conv2d(in_size, out_size, 1, 1, bias=False)
        self.use_csff = use_csff
        self.conv_1 = nn.Conv2d(in_size, out_size, 3, padding=1, bias=True)
        self.relu_1 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_2 = nn.Conv2d(out_size, out_size, 3, padding=1, bias=True)
        self.relu_2 = nn.LeakyReLU(relu_slope, inplace=False)
        self.conv_3 = nn.Conv2d(out_size, out_size, 1, padding=0, bias=False)
        self.conv_4 = nn.Conv2d(out_size, out_size, 1, padding=0, bias=False)      # unused (as in the authors' code)
        if downsample and use_csff:
            self.csff_enc = nn.Conv2d(out_size, out_size, 1, 1, bias=False)
            self.csff_dec = nn.Conv2d(out_size, out_size, 1, 1, bias=False)
        self.use_HIN = use_HIN
        if use_HIN:
            self.norm = nn.InstanceNorm2d(out_size // 2, affine=True)
        self.downsample = nn.Conv2d(out_size, out_size, 4, 2, 1, bias=False) if downsample else None

    def forward(self, x, enc=None, dec=None):
        out = self.conv_1(x)
        if self.use_HIN:
            out_1, out_2 = torch.chunk(out, 2, dim=1)
            out = torch.cat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_3(out))
        out = self.relu_2(self.conv_2(out))
        out = out + self.identity(x)
        if enc is not None and dec is not None:
            out = out + self.csff_enc(enc) + self.csff_dec(dec)
        if self.downsample is not None:
            return self.downsample(out), out
        return out


class UNetUpBlock(nn.Module):
    def __init__(self, in_size, out_size, relu_slope):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_size, out_size, kernel_size=2, stride=2, bias=True)
        self.conv_block = UNetConvBlock(in_size, out_size, False, relu_slope)

    def forward(self, x, bridge):
        return self.conv_block(torch.cat([self.up(x), bridge], 1))


class SAM(nn.Module):
    """Supervised attention module (MPRNet): the stage-1 image and attention-weighted features."""

    def __init__(self, n_feat, kernel_size=3, bias=True):
        super().__init__()
        p = kernel_size // 2
        self.conv1 = nn.Conv2d(n_feat, n_feat, kernel_size, padding=p, bias=bias)
        self.conv2 = nn.Conv2d(n_feat, 3, kernel_size, padding=p, bias=bias)
        self.conv3 = nn.Conv2d(3, n_feat, kernel_size, padding=p, bias=bias)

    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        x1 = x1 * torch.sigmoid(self.conv3(img))
        return x1 + x, img
