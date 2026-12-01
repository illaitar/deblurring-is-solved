"""Residual-in-residual dense block (ESRGAN) as DBGAN's deblurring generator uses it (models/modules/block.py):
convs with zero padding, LeakyReLU 0.2, residual scale 0.2, no normalisation. Module names follow the authors'
(conv1.0 ... conv5.0), so the checkpoint loads unchanged."""
import torch
import torch.nn as nn


def _conv(cin, cout, act):
    layers = [nn.Conv2d(cin, cout, 3, padding=1)]
    if act:
        layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class ResidualDenseBlock(nn.Module):
    """ResidualDenseBlock_5C: five densely connected convs, x + 0.2 * conv5(...)."""

    def __init__(self, nc=64, gc=32):
        super().__init__()
        self.conv1 = _conv(nc, gc, True)
        self.conv2 = _conv(nc + gc, gc, True)
        self.conv3 = _conv(nc + 2 * gc, gc, True)
        self.conv4 = _conv(nc + 3 * gc, gc, True)
        self.conv5 = _conv(nc + 4 * gc, nc, False)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat((x, x1), 1))
        x3 = self.conv3(torch.cat((x, x1, x2), 1))
        x4 = self.conv4(torch.cat((x, x1, x2, x3), 1))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5.mul(0.2) + x


class RRDB(nn.Module):
    """Three residual dense blocks, x + 0.2 * (...)."""

    def __init__(self, nc=64, gc=32):
        super().__init__()
        self.RDB1 = ResidualDenseBlock(nc, gc)
        self.RDB2 = ResidualDenseBlock(nc, gc)
        self.RDB3 = ResidualDenseBlock(nc, gc)

    def forward(self, x):
        return self.RDB3(self.RDB2(self.RDB1(x))).mul(0.2) + x


class Trunk(nn.Module):
    """ShortcutBlock_ZKH: x + sub2(sub1(x)), sub1 = the RRDBs, sub2 = one conv (the authors' LR_conv)."""

    def __init__(self, nf=64, nb=16, gc=32):
        super().__init__()
        self.sub1 = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.sub2 = nn.Sequential(nn.Conv2d(nf, nf, 3, padding=1))

    def forward(self, x):
        return x + self.sub2(self.sub1(x))
