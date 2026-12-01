"""The degradation representation of MSDI-Net: ConvEncoder (net_prior, basicsr/models/archs/encoder1.py, derived from
NVIDIA SPADE, CC BY-NC-SA 4.0) maps the frame, resized to 256x256, to a 256-channel 4x4 code; PriorUpsampling
(prior_upsampling of msdi_arch.py) turns it into the latent maps at 256, 128, 64 and 32 px. Spectral norms are folded."""
import torch.nn as nn
import torch.nn.functional as F


def _sn_in(cin, cout, stride, padding):
    """Authors' get_nonspade_norm_layer('spectralinstance'): spectral-norm conv without bias, then InstanceNorm."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=padding, bias=False),
                         nn.InstanceNorm2d(cout, affine=False))


class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.act = nn.LeakyReLU(0.2, False)
        self.conv_block = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.LeakyReLU(0.2, False),
                                        nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3))

    def forward(self, x):
        return self.act(x + self.conv_block(x))


class ConvEncoder(nn.Module):
    def __init__(self, ndf=64):
        super().__init__()
        self.layer1 = _sn_in(3, ndf, 2, 1)
        self.layer2 = _sn_in(ndf, ndf * 2, 2, 1)
        self.layer3 = _sn_in(ndf * 2, ndf * 4, 2, 1)
        self.layer4 = _sn_in(ndf * 4, ndf * 8, 2, 1)
        self.layer5 = _sn_in(ndf * 8, ndf * 8, 2, 1)
        self.layer6 = _sn_in(ndf * 8, ndf * 8, 1, 1)
        for i in range(5):
            setattr(self, f"res_{i}", ResnetBlock(ndf * 8))
        self.out = _sn_in(ndf * 8, ndf * 4, 1, 0)
        self.down = nn.AvgPool2d(2, 2)
        self.actvn = nn.LeakyReLU(0.2, False)
        self.pad_3 = nn.ReflectionPad2d(3)
        self.pad_1 = nn.ReflectionPad2d(1)
        self.conv_7x7 = nn.Conv2d(ndf, ndf, kernel_size=7, padding=0, bias=True)

    def forward(self, x):
        if x.size(2) != 256 or x.size(3) != 256:
            x = F.interpolate(x, size=(256, 256), mode="bilinear")
        x = self.layer1(x)
        x = self.conv_7x7(self.pad_3(self.actvn(x)))
        for layer in (self.layer2, self.layer3, self.layer4, self.layer5, self.layer6):
            x = layer(self.actvn(x))
        x = self.res_2(self.res_1(self.res_0(x)))
        x = self.res_4(self.res_3(self.down(x)))
        return self.out(self.pad_1(x))


class Up_ConvBlock(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim_in, dim_out, 3), nn.LeakyReLU(0.2, False),
            nn.Upsample(scale_factor=2),
            nn.ReflectionPad2d(1), nn.Conv2d(dim_out, dim_out, 3), nn.LeakyReLU(0.2, False))

    def forward(self, x):
        return self.conv_block(x)


class PriorUpsampling(nn.Module):
    def __init__(self, wf=64):
        super().__init__()
        self.conv_latent_init = Up_ConvBlock(4 * wf, 32 * wf)
        self.conv_latent_up2 = Up_ConvBlock(32 * wf, 16 * wf)
        self.conv_latent_up3 = Up_ConvBlock(16 * wf, 8 * wf)
        self.conv_latent_up4 = Up_ConvBlock(8 * wf, 4 * wf)
        self.conv_latent_up5 = Up_ConvBlock(4 * wf, 2 * wf)
        self.conv_latent_up6 = Up_ConvBlock(2 * wf, 1 * wf)

    def forward(self, z):
        l2 = self.conv_latent_up2(self.conv_latent_init(z))
        l3 = self.conv_latent_up3(l2)
        l4 = self.conv_latent_up4(l3)
        l5 = self.conv_latent_up5(l4)
        l6 = self.conv_latent_up6(l5)
        return [l6, l5, l4, l3]
