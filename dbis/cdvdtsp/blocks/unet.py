"""The two reconstruction U-Nets: ReconsVideo (CDVD-TSP model/recons_video.py RECONS_VIDEO, 3 frames + 1 mask in) and
SRN (CDVD-TSPNL basicsr/archs/srn.py, 64 feature channels in). Both: in block, two stride-2 encoder levels, two
transposed-conv decoder levels with additive skips, out block."""
import torch.nn as nn

from .resblock import ResBlock


def _down(cin, cout, k):
    return nn.Sequential(nn.Conv2d(cin, cout, k, 2, k // 2), nn.ReLU(inplace=True))


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 3, 2, 1, output_padding=1), nn.ReLU(inplace=True))


class ReconsVideo(nn.Module):
    def __init__(self, in_channels=3, n_sequence=3, out_channels=3, n_resblock=3, n_feat=32, kernel_size=5,
                 extra_channels=1):
        super().__init__()
        k, f, rb = kernel_size, n_feat, n_resblock
        self.inBlock = nn.Sequential(nn.Sequential(nn.Conv2d(in_channels * n_sequence + extra_channels, f, k, 1, k // 2),
                                                   nn.ReLU(inplace=True)), *[ResBlock(f, f, k) for _ in range(rb)])
        self.encoder_first = nn.Sequential(_down(f, 2 * f, k), *[ResBlock(2 * f, 2 * f, k) for _ in range(rb)])
        self.encoder_second = nn.Sequential(_down(2 * f, 4 * f, k), *[ResBlock(4 * f, 4 * f, k) for _ in range(rb)])
        self.decoder_second = nn.Sequential(*[ResBlock(4 * f, 4 * f, k) for _ in range(rb)], _up(4 * f, 2 * f))
        self.decoder_first = nn.Sequential(*[ResBlock(2 * f, 2 * f, k) for _ in range(rb)], _up(2 * f, f))
        self.outBlock = nn.Sequential(*[ResBlock(f, f, k) for _ in range(rb)], nn.Conv2d(f, out_channels, k, 1, k // 2))

    def encode(self, x):
        a = self.inBlock(x)
        b = self.encoder_first(a)
        return [a, b, self.encoder_second(b)]

    def forward(self, x):
        a, b, c = self.encode(x)
        d = self.decoder_first(self.decoder_second(c) + b)
        return self.outBlock(d + a)


class SRN(nn.Module):
    def __init__(self, out_channels=3, n_resblock=1, n_feat=32, kernel_size=5):
        super().__init__()
        k, f, rb = kernel_size, 2 * n_feat, n_resblock

        def res(c):
            return [ResBlock(c, c, k, leaky=True) for _ in range(rb)]

        self.inBlock = nn.Sequential(nn.Sequential(nn.Conv2d(f, f, k, 1, k // 2), nn.ReLU(inplace=True)), *res(f))
        self.encoder_first = nn.Sequential(_down(f, f, k), *res(f))
        self.encoder_second = nn.Sequential(_down(f, 2 * f, k), *res(2 * f))
        self.decoder_second = nn.Sequential(*res(2 * f), _up(2 * f, f))
        self.decoder_first = nn.Sequential(*res(f), _up(f, f))
        self.outBlock = nn.Sequential(*res(f))
        self.outBlock_post = nn.Sequential(nn.Conv2d(f, out_channels, k, 1, k // 2))

    def forward(self, x):
        a = self.inBlock(x)
        b = self.encoder_first(a)
        c = self.encoder_second(b)
        d = self.decoder_first(self.decoder_second(c) + b)
        return self.outBlock_post(self.outBlock(d + a))
