"""Token-map projections and resampling of ShuffleFormer: InputProj (conv + LeakyReLU to tokens), OutputProj (tokens to
a conv), Downsample (4x4 stride-2 conv), Upsample (2x2 stride-2 transposed conv). Tokens are (B, H*W, C); the map
size travels as an argument (the authors recover it as sqrt(L), which assumes square inputs)."""
import torch.nn as nn


class InputProj(nn.Module):
    def __init__(self, in_channel=3, out_channel=32):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_channel, out_channel, 3, 1, 1), nn.LeakyReLU(inplace=True))

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2).contiguous()


class OutputProj(nn.Module):
    def __init__(self, in_channel=64, out_channel=3):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_channel, out_channel, 3, 1, 1))

    def forward(self, x, hw):
        B, _, C = x.shape
        return self.proj(x.transpose(1, 2).view(B, C, *hw))


class Downsample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channel, out_channel, kernel_size=4, stride=2, padding=1))

    def forward(self, x, hw):
        B, _, C = x.shape
        x = x.transpose(1, 2).contiguous().view(B, C, *hw)
        return self.conv(x).flatten(2).transpose(1, 2).contiguous()


class Upsample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.deconv = nn.Sequential(nn.ConvTranspose2d(in_channel, out_channel, kernel_size=2, stride=2))

    def forward(self, x, hw):
        B, _, C = x.shape
        x = x.transpose(1, 2).contiguous().view(B, C, *hw)
        return self.deconv(x).flatten(2).transpose(1, 2).contiguous()
