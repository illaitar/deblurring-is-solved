"""The encoder of F-NAFNet: intro conv, the four encoder stages and the middle blocks. The full network (net.py,
FNAFNet) subclasses it, so its modules keep the authors' names (intro, encoders, downs, middle_blks)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.fblock import FBlock

FFT_WINDOWS = {32: (64, 32, 16, -1), 64: (64, -1, -1, -1)}     # Options/FNAFNet{32,64}-test.yml


class FNAFNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1, 1/2, 1/4, 1/8, 1/16 (after the middle blocks)] for the input
    replicate-padded to a multiple of 16 (as the benchmark adapter pads)."""

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), windows=(64, 32, 16, 8),
                 fft_windows=None, middle_window=8, middle_fft=-1, **_):
        super().__init__()
        fft_windows = tuple(FFT_WINDOWS[width] if fft_windows is None else fft_windows)
        self.windows, self.fft_windows = tuple(windows), fft_windows
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c, info = width, []
        for s, n in enumerate(enc):
            self.encoders.append(nn.Sequential(*[FBlock(c, windows[s], fft_windows[s]) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            info.append({"num_chs": c, "reduction": 2 ** s, "module": f"encoders.{s}"})
            c *= 2
        self.middle_blks = nn.Sequential(*[FBlock(c, middle_window, middle_fft) for _ in range(middle)])
        info.append({"num_chs": c, "reduction": 2 ** len(enc), "module": "middle_blks"})
        self.feature_info = info
        self.mult = 2 ** len(enc)

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) else x

    def encode(self, inp):
        x = self.intro(inp)
        feats = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]

    def forward(self, x):
        return self.encode(self.pad(x))
