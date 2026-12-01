"""Token-map projections and resampling of Stoformer: InputProj (3x3 conv + LeakyReLU), OutputProj (3x3 conv),
Downsample (4x4 stride-2 conv), Upsample (2x2 stride-2 transposed conv). Token maps are [B, H*W, C]."""
import torch.nn as nn


def _to_map(x, H, W):
    B, L, C = x.shape
    return x.transpose(1, 2).contiguous().view(B, C, H, W)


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

    def forward(self, x, H, W):
        B, L, C = x.shape
        return self.proj(x.transpose(1, 2).view(B, C, H, W))


class Downsample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channel, out_channel, 4, 2, 1))

    def forward(self, x, H, W):
        return self.conv(_to_map(x, H, W)).flatten(2).transpose(1, 2).contiguous()


class Upsample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.deconv = nn.Sequential(nn.ConvTranspose2d(in_channel, out_channel, 2, 2))

    def forward(self, x, H, W):
        return self.deconv(_to_map(x, H, W)).flatten(2).transpose(1, 2).contiguous()
