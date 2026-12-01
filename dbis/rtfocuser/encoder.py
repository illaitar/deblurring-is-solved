"""The encoder of RT-Focuser: stem and the five LD_Block stages (max-pooled between them). The full network (net.py)
subclasses it, so the weights keep the authors' names (stem, encoder1 ... encoder5)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.ldblock import LD_Block, conv_block


class RTFocuserEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [x1 (1/1), x2 (1/2), x3 (1/4), x4 (1/8), x5 (1/16)] for the input
    replicate-padded to a multiple of 16 (as the benchmark pads it)."""
    mult = 16

    def __init__(self, dims=(16, 32, 128, 160, 256), depths=(3, 4, 4, 3, 2), kernels=(3, 3, 7, 7, 7), **_):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(2, 2)
        self.stem = conv_block(3, dims[0])
        ins = (dims[0],) + tuple(dims[:-1])
        for i in range(5):
            setattr(self, f"encoder{i + 1}", LD_Block(ins[i], dims[i], depths[i], kernels[i]))
        self.feature_info = [{"num_chs": d, "reduction": 2 ** i, "module": f"encoder{i + 1}"} for i, d in enumerate(dims)]

    def encode(self, x):
        x = self.encoder1(self.stem(x))
        feats = [x]
        for i in range(2, 6):
            x = getattr(self, f"encoder{i}")(self.Maxpool(x))
            feats.append(x)
        return feats

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
