"""The parts of MMP-RNN around the recurrence (the authors' model/MMPRNN.py): MMAM (prior-driven feature scaling), the
per-frame front of the RNN cell, the full RDB cell, CAT fusion of five cell outputs and the reconstructor."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RDB, RDB_DS, CALayer, RDNet, conv1x1, conv3x3, conv5x5
from .prior import UNet


class MMAMLayer(nn.Module):
    """x * (1 + conv1x1(leaky(conv1x1(prior))))."""

    def __init__(self, n_feats):
        super().__init__()
        self.MMAM_conv0 = nn.Conv2d(1, n_feats // 2, 1)
        self.MMAM_conv1 = nn.Conv2d(n_feats // 2, n_feats, 1)

    def forward(self, x, y):
        return x * (self.MMAM_conv1(F.leaky_relu(self.MMAM_conv0(y), 0.1)) + 1)


class CellFront(nn.Module):
    """The part of the authors' RDBCell that sees only the current frame: features at 1 (F_B0, MMAM-scaled), 1/2 (F_B1)
    and 1/4 (F_B2 = `mid`)."""

    def __init__(self, n_feats=18, **_):
        super().__init__()
        self.n_feats = n_feats
        self.F_B0 = conv5x5(3, n_feats)
        self.MMAM1 = MMAMLayer(n_feats)
        self.F_B1 = RDB_DS(n_feats, n_feats, 2 * n_feats, 3)
        self.F_B2 = RDB_DS(2 * n_feats, int(n_feats * 3 / 2), 2 * n_feats, 3)
        self.prior = UNet()

    def front(self, x):
        f0 = self.MMAM1(self.F_B0(x), self.prior(x))
        f1 = self.F_B1(f0)
        return [f0, f1, self.F_B2(f1)]


class RDBCell(CellFront):
    """forward(x, s_last, mid_last) -> (h, s, mid), the authors' RDBCell."""

    def __init__(self, n_feats=18, n_blocks_a=9, **_):
        super().__init__(n_feats)
        self.F_R = RDNet(5 * n_feats, 2 * n_feats, 3, n_blocks_a)
        self.F_h = nn.Sequential(conv3x3(5 * n_feats, n_feats), RDB(n_feats, n_feats, 3), conv3x3(n_feats, n_feats))

    def forward(self, x, s_last, mid_last):
        mid = self.front(x)[2]
        out = self.F_R(torch.cat([mid, mid_last, s_last], 1))
        return out, self.F_h(out), mid


class CAT(nn.Module):
    """Concatenate the cell outputs of frames t-2 .. t+2, channel attention, 1x1 conv."""

    def __init__(self, n_feats=18, frames=5):
        super().__init__()
        self.fusion = conv1x1(frames * 5 * n_feats, 5 * n_feats)
        self.ca = CALayer(frames * 5 * n_feats)

    def forward(self, hs):
        return self.fusion(self.ca(torch.cat(hs, 1)))


class Reconstructor(nn.Module):
    def __init__(self, n_feats=18, n_blocks_b=10):
        super().__init__()
        self.D_Net = RDNet(5 * n_feats, 2 * n_feats, 3, n_blocks_b)
        self.model = nn.Sequential(
            nn.ConvTranspose2d(5 * n_feats, 2 * n_feats, 3, stride=2, padding=1, output_padding=1),
            nn.ConvTranspose2d(2 * n_feats, n_feats, 3, stride=2, padding=1, output_padding=1),
            conv5x5(n_feats, 3))

    def forward(self, x):
        return self.model(self.D_Net(x))
