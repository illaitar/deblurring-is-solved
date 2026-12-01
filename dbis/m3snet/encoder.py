"""The encoder of M3SNet: intro conv, four NAFBlock stages and the attention bottleneck. The full network (net.py)
subclasses it, so its modules keep the authors' names (intro, encoders, downs, middle_blks)."""
import torch.nn as nn
import torch.nn.functional as F

from ..nafnet.encoder import tlc_window
from .blocks.attention import Attention
from .blocks.nafblock import Block


class M3SNetEncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> [1/1, 1/2, 1/4, 1/8 skip features, 1/16 bottleneck (after the attention)], for the
    input replicate-padded to a multiple of 16."""

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, tlc=None, train_crop=256, fast=False, **_):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c, info = width, []
        for s, n in enumerate(enc):
            self.encoders.append(nn.Sequential(*[Block(c, tlc_window(tlc, train_crop, s), fast) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            info.append({"num_chs": c, "reduction": 2 ** s, "module": f"encoders.{s}"})
            c *= 2
        self.middle_blks = nn.Sequential(*[Attention(c, 8, False) for _ in range(middle)])
        info.append({"num_chs": c, "reduction": 2 ** len(enc), "module": "middle_blks"})
        self.feature_info = info
        self.mult = 2 ** len(enc)

    def encode(self, inp):
        x = self.intro(inp)
        feats = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
