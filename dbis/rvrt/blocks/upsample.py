"""The pixel-shuffle upsampler of RVRT (network_rvrt.py Upsample), on (n, c, d, h, w) tensors."""
import math

import torch.nn as nn

from .common import ND_C, Permute


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv3d(num_feat, 4 * num_feat, kernel_size=(1, 3, 3), padding=(0, 1, 1)))
                m.append(Permute(*ND_C))
                m.append(nn.PixelShuffle(2))
                m.append(Permute(*ND_C))
                m.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
            m.append(nn.Conv3d(num_feat, num_feat, kernel_size=(1, 3, 3), padding=(0, 1, 1)))
        elif scale == 3:
            m.append(nn.Conv3d(num_feat, 9 * num_feat, kernel_size=(1, 3, 3), padding=(0, 1, 1)))
            m.append(Permute(*ND_C))
            m.append(nn.PixelShuffle(3))
            m.append(Permute(*ND_C))
            m.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
            m.append(nn.Conv3d(num_feat, num_feat, kernel_size=(1, 3, 3), padding=(0, 1, 1)))
        else:
            raise ValueError(f"scale {scale} is not supported")
        super().__init__(*m)
