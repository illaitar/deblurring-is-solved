"""ORNet (Beyond-the-Ground-Truth arch/ORNet_arch.py): the plain NAFNet U-Net of dbis.nafnet (global channel
attention) with a 4-channel intro conv: the image and a constant map of the refinement strength c. The map covers the
zero-padded image (multiple of 16) as in the authors' code, so its border response is theirs; the residual is added to
the padded image and the padding cropped."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...nafnet.net import NAFNet


class ORNet(NAFNet):
    """forward(inp [B, 3, H, W] in [0, 1], c) -> [B, 3, H, W]. test_refinement.py: width 64, enc 1, 1, 1, 1, middle 1,
    dec 1, 1, 1, 1."""

    def __init__(self, width=64, enc=(1, 1, 1, 1), middle=1, dec=(1, 1, 1, 1)):
        super().__init__(width, tuple(enc), middle, tuple(dec), tlc=None)
        self.intro = nn.Conv2d(4, width, 3, padding=1)

    def forward(self, inp, c=0.3):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult))
        cmap = torch.full((inp.shape[0], 1, *inp.shape[-2:]), c, device=inp.device, dtype=inp.dtype)
        *skips, x = self.encode(torch.cat([inp, cmap], 1))
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(up(x) + skip)
        return (self.ending(x) + inp)[..., :h, :w]
