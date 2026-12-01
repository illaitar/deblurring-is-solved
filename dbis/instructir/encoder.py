"""The encoder of InstructIR: intro conv, encoder stages (NAFBlocks, then an ICB) and the middle blocks. The full
network subclasses it, so the weights keep the authors' names. The instruction embedding is the buffer `txt`."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.icb import ICB
from .blocks.nafblock import NAFBlock


class InstructIREncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> skips at 1, 1/2, 1/4, 1/8 (after each stage's ICB) and the bottleneck at 1/16
    (after the middle blocks), for the input replicate-padded to a multiple of 16."""

    def __init__(self, width=32, enc=(2, 2, 4, 8), middle=4, txtdim=256, **_):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.enc_cond, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        self.register_buffer("txt", torch.zeros(1, txtdim))
        c, info = width, []
        for s, n in enumerate(enc):
            self.encoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.enc_cond.append(ICB(c, txtdim))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            info.append({"num_chs": c, "reduction": 2 ** s, "module": f"enc_cond.{s}"})
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c) for _ in range(middle)])
        info.append({"num_chs": c, "reduction": 2 ** len(enc), "module": "middle_blks"})
        self.feature_info = info
        self.mult = 2 ** len(enc)

    def encode(self, inp):
        """inp already padded to a multiple of self.mult."""
        x = self.intro(inp)
        txt = self.txt.expand(inp.shape[0], -1)
        feats = []
        for enc, cond, down in zip(self.encoders, self.enc_cond, self.downs):
            x = cond(enc(x), txt)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
