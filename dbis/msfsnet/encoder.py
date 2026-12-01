"""The encoder of MSFS-Net: head conv, octave blocks, the residual encoder stages, the two stride-2 downsamplings and the
latent RCABs. The full network (net.py) subclasses it, so the weights keep the authors' names (conv, octblock, Encoder,
latent). octblock holds all six octave blocks (one ModuleList in the authors' code); 3-5 belong to the decoder.
Encoder[0] is built and loaded but never used: the authors' forward overwrites its output (down_1 = Encoder[1](x_1))."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.conv import BasicConv, DownBlock, EBlock
from .blocks.octave import OctBlock
from .blocks.rcab import RCAB


def tlc_window(tlc, scale, train_crop=256, base=384):
    """TLC window at 1 / 2**scale as the authors' dry run at the training crop fixes it (None without TLC)."""
    return None if not tlc else (train_crop >> scale) * base // train_crop


class MSFSNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [x_1 (1/1), x_2 (1/2), down_2 (1/4), latent (1/4)], 64 channels each, for the
    input replicate-padded to a multiple of 4 as the benchmark pads it."""

    def __init__(self, num_rcab=30, tlc=False, mult=4, **_):
        super().__init__()
        c = 64
        self.conv = BasicConv(3, c, 3, relu=True)
        self.latent = nn.Sequential(*[RCAB(c, tlc_window(tlc, 2)) for _ in range(10)])
        self.Encoder = nn.ModuleList([EBlock(c), DownBlock(2, c, c), EBlock(c), DownBlock(2, c, c)])
        self.octblock = nn.ModuleList([OctBlock(c, c) for _ in range(4)] + [OctBlock(2 * c, c) for _ in range(2)])
        self.mult = mult
        self.feature_info = [{"num_chs": c, "reduction": 1, "module": "octblock.0"},
                             {"num_chs": c, "reduction": 2, "module": "octblock.1"},
                             {"num_chs": c, "reduction": 4, "module": "Encoder.3"},
                             {"num_chs": c, "reduction": 4, "module": "latent"}]

    def _pad_input(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

    def encode(self, inp):
        _, _, x_1 = self.octblock[0](self.conv(inp))
        down_1 = self.Encoder[1](x_1)
        _, _, x_2 = self.octblock[1](down_1)
        down_2 = self.Encoder[3](self.Encoder[2](x_2))
        _, _, x_4 = self.octblock[2](down_2)
        return [x_1, down_1, x_2, down_2, self.latent(x_4)]

    def forward(self, x):
        x_1, _, x_2, down_2, lat = self.encode(self._pad_input(x))
        return [x_1, x_2, down_2, lat]
