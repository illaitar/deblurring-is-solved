"""The encoder of R2R: intro conv and the NAFNet key encoder (four stages and the middle block). The full network
(net.py) subclasses it, so its weights keep the authors' names (intro.*, encoder.encoders.*, encoder.downs.*,
encoder.middle_blks.*)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.nafblock import NAFBlock


def tlc_window(tlc, train_crop, scale):
    """TLC window at 1 / 2**scale: the authors' AvgPool2d takes 1.5 x the map size of the 224 dry run there."""
    return None if not tlc else (train_crop >> scale) * (3 * train_crop // 2) // train_crop


class NAFKeyEncoder(nn.Module):
    def __init__(self, width, middle, enc, tlc, train_crop):
        super().__init__()
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        c = width
        for s, n in enumerate(enc):
            self.encoders.append(nn.Sequential(*[NAFBlock(c, tlc_window(tlc, train_crop, s)) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c, tlc_window(tlc, train_crop, len(enc))) for _ in range(middle)])


class R2REncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (width), 1/2, 1/4, 1/8, 1/16 (16 width, after the middle block)] for
    the input padded to a multiple of 16."""

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, tlc=None, train_crop=224, **_):
        super().__init__()
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoder = NAFKeyEncoder(width, middle, enc, tlc, train_crop)
        self.mult = 2 ** len(enc)
        self.feature_info = [{"num_chs": width << s, "reduction": 2 ** s, "module": f"encoder.encoders.{s}"}
                             for s in range(len(enc))]
        self.feature_info.append({"num_chs": width << len(enc), "reduction": 2 ** len(enc),
                                  "module": "encoder.middle_blks"})

    def encode(self, inp):
        x = self.intro(inp)
        feats = []
        for enc, down in zip(self.encoder.encoders, self.encoder.downs):
            x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.encoder.middle_blks(x)]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
