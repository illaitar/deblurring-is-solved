"""The full network of XYScanNet: XYScanNet (XYScanNetP of the authors, config_stage2.yaml) with restore(), and fold()
(the authors' checkpoint -> our state dict). See dbis/xyscannet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.clff import CLFF
from .blocks.strip_vssb import Upsample
from .encoder import XYScanNetEncoder, _level

try:
    from .blocks import fast as _fast           # dbisf: needs triton
except ImportError:                             # pragma: no cover
    _fast = None


class XYScanNet(Restorer, XYScanNetEncoder):
    """Three-level U-Net: feed-forward Strip_VSSBs in the encoder, Strip_VSSBs with Intra/Inter VSSM (Mamba scans
    along rows and columns) in the decoder, CLFF cross-level fusion of the skips. forward(x [B, 3, H, W] in [0, 1]):
    x - 0.5, replicate pad to a multiple of 4 (the benchmark adapter; GoPro frames need none), first output + 0.5.
    Defaults of restore: the whole frame, float32.

    fast=True (dbisf): the same modules, weights and state dict, run by blocks/fast.py on channels-last token maps
    with the selective scan in our Triton kernel (blocks/scan_triton.py); restore() defaults to float16 autocast and
    torch.compile (mode compile_mode) on the first call. Inference only."""
    kind = "image"
    train_checkpoint = ("Strip_VSSB",)

    def __init__(self, dim=144, num_blocks=(3, 3, 6), vssm_expansion_factor=1, ffn_expansion_factor=1, bias=False,
                 fast=False, compile_mode="max-autotune"):
        super().__init__(dim, num_blocks, vssm_expansion_factor, ffn_expansion_factor, bias)
        v, f = vssm_expansion_factor, ffn_expansion_factor
        self.decoder_level3 = _level(dim * 4, num_blocks[2], True, v, f, bias)
        self.up3_2 = Upsample(dim * 4)
        self.clff_level2 = CLFF(dim * 2, dim, dim * 4, bias)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = _level(dim * 2, num_blocks[1], True, v, f, bias)
        self.up2_1 = Upsample(dim * 2)
        self.clff_level1 = CLFF(dim, dim * 2, dim * 4, bias)
        self.reduce_chan_level1 = nn.Conv2d(dim * 2, dim, 1, bias=bias)
        self.decoder_level1 = _level(dim, num_blocks[0], True, v, f, bias)
        self.output = nn.Conv2d(dim, 3, 3, padding=1, bias=bias)
        self.fast, self.compile_mode = fast, compile_mode

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    @property
    def defaults(self):
        return dict(self._defaults(), compile=self.compile_mode if self.fast else False, out="float")

    def restore(self, frames, **options):
        if self.fast and "compile" not in options:
            options["compile"] = self.compile_mode
        return super().restore(frames, **options)

    def forward(self, x):
        if self.fast:
            return _fast.forward(self, x)
        h, w = x.shape[-2:]
        inp = self.prep(x)
        e1, e2, e3 = self.encode(inp)
        e1_2 = F.interpolate(e1, scale_factor=0.5)
        e2_1 = F.interpolate(e2, scale_factor=2)
        e3_2 = F.interpolate(e3, scale_factor=2)
        e3_1 = F.interpolate(e3_2, scale_factor=2)
        e1 = self.clff_level1(e1, e2_1, e3_1)
        e2 = self.clff_level2(e2, e1_2, e3_2)
        d3 = self.decoder_level3(e3)
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat((self.up3_2(d3), e2), dim=1)))
        d1 = self.decoder_level1(self.reduce_chan_level1(torch.cat((self.up2_1(d2), e1), dim=1)))
        y = self.output(d1) + inp
        return y[..., :h, :w] + 0.5

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (nn.DataParallel state dict, keys 'module.') -> our state dict: names unchanged."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
