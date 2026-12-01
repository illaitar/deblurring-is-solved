"""The full network of DBGAN (the deblurring generator, RRDBNet nf 64 nb 16 gc 32, scale 1) and fold()."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .encoder import DBGANEncoder


class DBGAN(Restorer, DBGANEncoder):
    """clamp(x + G(x), 0, 1), G = conv, RRDB trunk with shortcut, conv + LeakyReLU, conv. Fully convolutional with
    stride 1: no padding of the frame. restore() default: the whole frame, float32 (the benchmark preset)."""
    kind = "image"
    train_checkpoint = ("RRDB",)

    def __init__(self, nf=64, nb=16, gc=32):
        super().__init__(nf, nb, gc)
        self.model.append(nn.Conv2d(nf, nf, 3, padding=1))          # model.2 (HR_conv0)
        self.model.append(nn.LeakyReLU(0.2, inplace=True))          # model.3
        self.model.append(nn.Conv2d(nf, 3, 3, padding=1))           # model.4 (HR_conv1)

    def forward(self, x):
        return torch.clamp(x + self.model(x), min=0, max=1)

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' G.pth (a plain state dict) -> our state dict: the names are the same."""
    return {k: v.float().contiguous() for k, v in sd.items()}
