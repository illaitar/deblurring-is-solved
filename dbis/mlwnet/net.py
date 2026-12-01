"""The full MLWNet (encoder.py, then Fusion and Decoder of WaveletBlocks) and fold(). See dbis/mlwnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.common import tlc_window
from .blocks.wavelet import WaveletBlock
from .encoder import MLWNetEncoder


def _up(c):
    return nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2))


class Fusion(nn.Module):
    def __init__(self, dim, tlc):
        super().__init__()
        self.up43 = _up(dim * 8)
        self.d3 = nn.Sequential(*[WaveletBlock(dim * 4, tlc_window(tlc, 2)) for _ in range(2)])
        self.up32 = _up(dim * 4)
        self.d2 = nn.Sequential(*[WaveletBlock(dim * 2, tlc_window(tlc, 1)) for _ in range(2)])

    def forward(self, x4, x3, x2, x1):
        x3 = self.d3(self.up43(x4) + x3)
        x2n = self.d2(self.up32(x3) + x2)
        return x4, x3, x2n, x2, x1


class Head(nn.Module):
    """Deblur_head: one 3x3 conv (only head1 runs at inference; head2-4 are the training side outputs)."""

    def __init__(self, cin):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(cin, 3, 3, padding=1))

    def forward(self, x):
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, dim, tlc):
        super().__init__()
        self.head4, self.head3, self.head2, self.head1 = Head(dim * 8), Head(dim * 4), Head(dim * 2), Head(dim)
        self.up43, self.up32, self.up21 = _up(dim * 8), _up(dim * 4), _up(dim * 2)
        for s in range(4):
            setattr(self, f"d{s + 1}", nn.Sequential(*[WaveletBlock(dim * 2 ** s, tlc_window(tlc, s)) for _ in range(2)]))
        self.alpha = nn.Parameter(torch.zeros(1, dim * 2, 1, 1))

    def forward(self, x4, x3, x2_fused, x2_enc, x1):
        # authors: Decoder(x4, x3, x3_b, x2, x2_b, x1) with x2 = fused 1/2 map; x3_b, x2_b unused
        x = self.d4(x4)
        x = self.d3(self.up43(x) + x3)
        x = self.d2(self.up32(x) + x2_fused)
        x = self.d1(self.up21(x + x2_fused * self.alpha) + x1)
        return self.head1(x)


class MLWNet(Restorer, MLWNetEncoder):
    """MLWNet (Gao et al., CVPR 2024), width dim (64 = MLWNet-B). tlc=True: MLWNet_Local(base_size=384), the
    authors' eval configuration (TLC windows 384/192/96/48 at 1/1..1/8). forward(x [B, 3, H, W] in [0, 1]) pads to a
    multiple of 16 by replication (as the benchmark adapter) and crops back; returns the full-resolution output."""
    kind = "image"
    train_checkpoint = ("NAFBlock", "WaveletBlock")

    def __init__(self, dim=64, tlc=False):
        super().__init__(dim, tlc)
        self.fusion = Fusion(dim, tlc)
        self.decoder = Decoder(dim, tlc)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = self.pad(inp)
        y = self.decoder(*self.fusion(*self.encoder(x))) + x
        return y[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (key "params") -> our state dict: the same names, the side heads kept. The authors'
    DWT / IDWT submodules hold the same filter tensors as their LWN a second time (.wavedec.dec_*, .waverec.rec_*);
    those duplicate keys are dropped."""
    out = {}
    for k, v in sd.items():
        k = k[7:] if k.startswith("module.") else k
        if ".wavedec." in k or ".waverec." in k:
            continue
        out[k] = v.float().contiguous()
    return out
