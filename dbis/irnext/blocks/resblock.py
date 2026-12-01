"""ResBlock of IRNeXt and the stages built of it (EBlock / DBlock of the authors, identical: num_res blocks, the last
with a DeepPoolLayer)."""
import torch.nn as nn

from .conv import BasicConv
from .deeppool import DeepPoolLayer


class ResBlock(nn.Module):
    def __init__(self, cin, cout, filter=False):  # noqa: A002
        super().__init__()
        self.main = nn.Sequential(BasicConv(cin, cout, 3, 1, relu=True),
                                  DeepPoolLayer(cin, cout) if filter else nn.Identity(),
                                  BasicConv(cout, cout, 3, 1, relu=False))

    def forward(self, x):
        return self.main(x) + x


class Stage(nn.Module):
    """EBlock / DBlock: .layers = num_res ResBlocks."""

    def __init__(self, c, num_res):
        super().__init__()
        self.layers = nn.Sequential(*[ResBlock(c, c) for _ in range(num_res - 1)], ResBlock(c, c, filter=True))

    def forward(self, x):
        return self.layers(x)
