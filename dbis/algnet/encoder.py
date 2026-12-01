"""The encoder of ALGNet: intro conv, the four encoder stages (each down step merged with the SFE features of the
downscaled input by FAM) and the middle blocks. ALGNet (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.basicblock import BasicBlock
from .blocks.sfe import FAM, SFE


def tlc_window(tlc, train_crop, scale):
    """TLC window at 1 / 2**scale (algnet.py ALGNetLocal: base 1.5 x the 256 training crop, fixed by a dry run at that
    size): (train_crop >> scale) * base // train_crop. None without TLC."""
    return None if not tlc else (train_crop >> scale) * (3 * train_crop // 2) // train_crop


class ALGNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (width ch), 1/2, 1/4, 1/8, 1/16 (after the middle blocks)] for the
    input padded to a multiple of 16."""

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, tlc=False, train_crop=256, fast=False, **_):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c, info = width, []
        for s, n in enumerate(enc):
            self.encoders.append(nn.Sequential(*[BasicBlock(c, tlc_window(tlc, train_crop, s), fast) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            info.append({"num_chs": c, "reduction": 2 ** s, "module": f"encoders.{s}"})
            c *= 2
        self.middle_blks = nn.Sequential(*[BasicBlock(c, tlc_window(tlc, train_crop, len(enc)), fast) for _ in range(middle)])
        info.append({"num_chs": c, "reduction": 2 ** len(enc), "module": "middle_blks"})
        self.SFE2, self.SFE4, self.SFE8 = SFE(width * 2), SFE(width * 4), SFE(width * 8)
        self.FAM2, self.FAM4, self.FAM8 = FAM(width * 2), FAM(width * 4), FAM(width * 8)
        self.feature_info = info
        self.mult = 2 ** len(enc)

    def _pad16(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) else x

    def encode(self, inp):
        """inp padded to a multiple of 16 -> (skips, bottleneck, (x_2, x_4, x_8) the nearest-downscaled inputs)."""
        x_2 = F.interpolate(inp, scale_factor=0.5)
        x_4 = F.interpolate(x_2, scale_factor=0.5)
        x_8 = F.interpolate(x_4, scale_factor=0.5)
        zs = (self.SFE2(x_2), self.SFE4(x_4), self.SFE8(x_8))
        fams = (self.FAM2, self.FAM4, self.FAM8)
        x = self.intro(inp)
        skips = []
        for i, (enc, down) in enumerate(zip(self.encoders, self.downs)):
            x = enc(x)
            skips.append(x)
            x = down(x)
            if i < 3:
                x = fams[i](x, zs[i])
        return skips, self.middle_blks(x), (x_2, x_4, x_8)

    def forward(self, x):
        skips, mid, _ = self.encode(self._pad16(x))
        return skips + [mid]
