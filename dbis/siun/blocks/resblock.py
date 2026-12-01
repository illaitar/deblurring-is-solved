"""The residual block and the residual dense block of SIUN (src/model/model.py)."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """conv 3x3 -> ReLU -> conv 3x3, plus the input. Holds references to the two convs (registered by the network under
    their Keras names), so it has no parameters of its own."""

    def __init__(self, a, b):
        super().__init__()
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)

    def forward(self, x):
        return self.b(torch.relu(self.a(x))) + x


def run_res(x, blocks):
    for blk in blocks:
        x = blk(x)
    return x


class RDB(nn.Module):
    """Residual dense block: n bias-free 3x3 convs with growth g, each ReLU output concatenated, a 1x1 fusion, plus the
    input. References only (see ResBlock)."""

    def __init__(self, dense, fuse):
        super().__init__()
        object.__setattr__(self, "dense", list(dense))
        object.__setattr__(self, "fuse", fuse)

    def forward(self, f):
        s = f
        for m in self.dense:
            f = torch.cat([f, torch.relu(m(f))], 1)
        return self.fuse(f) + s
