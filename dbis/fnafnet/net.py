"""The full network of F-NAFNet: FNAFNet (encoder of encoder.py, then the decoder; restore() of dbis/restore.py) and
fold() (the authors' checkpoint -> the state dict of FNAFNet). See dbis/fnafnet/__init__.py."""
import torch.nn as nn

from ..restore import Restorer
from .blocks.fblock import FBlock
from .encoder import FNAFNetEncoder


class FNAFNet(Restorer, FNAFNetEncoder):
    """U-Net of F-NAFBlocks, width 32 or 64 (enc 1, 1, 1, 28; middle 1; dec 1, 1, 1, 1). forward(x [B, 3, H, W] in
    [0, 1]) replicate-pads to a multiple of 16 (the benchmark adapter) and crops back. Default of restore(): whole
    frame, fp16 autocast (the leaderboard preset: the benchmark passed its 20-frame fp16 check); the windows inside the blocks are part of the architecture."""
    kind = "image"
    train_checkpoint = ("FBlock",)

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), windows=(64, 32, 16, 8),
                 fft_windows=None, middle_window=8, middle_fft=-1):
        super().__init__(width, enc, middle, dec, windows, fft_windows, middle_window, middle_fft)
        wd, fd = self.windows[::-1], self.fft_windows[::-1]
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for i, n in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[FBlock(c, wd[i], fd[i]) for _ in range(n)]))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = self.pad(inp)
        *skips, x = self.encode(inp)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(up(x) + skip)
        return (self.ending(x) + inp)[..., :h, :w]

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params" of FNAFNet{32,64}.pth) -> ours: the names are the same, nothing is folded
    (the FFT branch reads the normalised input and joins before beta, so folding would not be exact)."""
    return {k: v.float().contiguous() for k, v in sd.items()}
