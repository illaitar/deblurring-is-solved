"""The full network of InstructIR and fold(). See dbis/instructir/__init__.py."""
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.icb import ICB
from .blocks.nafblock import NAFBlock
from .encoder import InstructIREncoder


class InstructIR(Restorer, InstructIREncoder):
    """InstructIR-7D (width 32, enc 2, 2, 4, 8, middle 4, dec 2, 2, 2, 2, text dim 256), conditioned on the stored
    deblurring instruction embedding. forward(x [B, 3, H, W] in [0, 1]): replicate pad to 16 (as the benchmark adapter
    does; the authors' own zero pad is then a no-op), crop back. Preset: whole frame, batch 1, fp32."""
    kind = "image"
    train_checkpoint = ("NAFBlock", "ICB")

    def __init__(self, width=32, enc=(2, 2, 4, 8), middle=4, dec=(2, 2, 2, 2), txtdim=256):
        super().__init__(width, enc, middle, txtdim)
        self.ups, self.decoders, self.dec_cond = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for n in dec:
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(c) for _ in range(n)]))
            self.dec_cond.append(ICB(c, txtdim))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        txt = self.txt.expand(inp.shape[0], -1)
        *skips, x = self.encode(inp)
        for up, dec, cond, skip in zip(self.ups, self.decoders, self.dec_cond, reversed(skips)):
            x = cond(dec(up(x) + skip), txt)
        return (self.ending(x) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd, txt):
    """sd: the authors' image-model state dict (im_instructir-7d.pt); txt: {"txt": [1, 256]}, the instruction embedding
    (first output of LMHead(bge-micro-v2("Please, clean up this blurry photo.")), lm_instructir-7d.pt).
    The authors' keys are kept unchanged."""
    out = {k: v.float().contiguous() for k, v in sd.items()}
    out["txt"] = txt["txt"].float().reshape(1, -1).contiguous()
    return out
