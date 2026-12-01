"""One scale of DeepDeblur (src/model/ResNet.py, mean_shift=False): head conv, n_resblocks ResBlocks and tail conv in
one nn.Sequential named body (the authors' weight names), and the up path conv_end (conv to 12 channels + PixelShuffle 2)."""
import torch.nn as nn

from .resblock import ResBlock, conv


class ResNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, n_feats=64, kernel_size=5, n_resblocks=19):
        super().__init__()
        self.body = nn.Sequential(conv(in_channels, n_feats, kernel_size),
                                  *[ResBlock(n_feats, kernel_size) for _ in range(n_resblocks)],
                                  conv(n_feats, out_channels, kernel_size))

    def features(self, x):
        """The trunk features (after the last ResBlock, before the tail conv)."""
        for m in self.body[:-1]:
            x = m(x)
        return x

    def forward(self, x):
        return self.body[-1](self.features(x))


class ConvEnd(nn.Module):
    def __init__(self, in_channels=3, out_channels=12, kernel_size=5, ratio=2):
        super().__init__()
        self.uppath = nn.Sequential(conv(in_channels, out_channels, kernel_size), nn.PixelShuffle(ratio))

    def forward(self, x):
        return self.uppath(x)
