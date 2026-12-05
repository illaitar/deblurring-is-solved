"""The full network of BioIR: BioIR (the encoder of encoder.py, then the decoder; restore() of dbis/restore.py) and
fold() (the authors' Lightning checkpoint -> the state dict of BioIR). See dbis/bioir/__init__.py."""
import torch.nn as nn

from ..restore import Restorer
from .blocks.attblock import AttBlock
from .blocks.resize import Fuse, Upsample
from .encoder import BioIREncoder


class BioIR(Restorer, BioIREncoder):
    """Three-level U-Net of AttBlocks (6, 6, 14 blocks; 4 refinement), dim 48, as the All_in_One 5D release.
    forward(x) takes [B, 3, H, W] in [0, 1], any H, W (replicate-padded to a multiple of 16 inside, as the benchmark
    adapter pads; the authors' crop_img cuts to a multiple of 16 instead). Defaults of restore: the whole frame,
    batch 1, fp16 autocast (the benchmark's precision for this method).
    precision="fp32", reduce_chan=False, mult=8: dbis-BioIR-UniMotionDeblur, the DeepRFTv3 fork's BioIR (the unused
    reduce_chan_level2 conv removed) as its benchmark adapter runs it (replicate pad to 8, float32)."""
    kind = "image"
    train_checkpoint = ("AttBlock",)

    def __init__(self, dim=48, num_blocks=(6, 6, 14), num_refinement_blocks=4, ffn_expansion_factor=3, bias=False,
                 precision="fp16", reduce_chan=True, mult=16):
        super().__init__(dim, num_blocks, ffn_expansion_factor, bias, mult=mult)
        f = ffn_expansion_factor
        self.precision = precision
        self.decoder_level3 = nn.Sequential(*[AttBlock(dim * 4, f, bias) for _ in range(num_blocks[2])])
        self.up3_2 = Upsample(dim * 4)
        if reduce_chan:          # unused by forward, kept as the authors (DeepRFTv3 fork: none, reduce_chan=False)
            self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = nn.Sequential(*[AttBlock(dim * 2, f, bias) for _ in range(num_blocks[1])])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(*[AttBlock(dim, f, bias) for _ in range(num_blocks[0])])
        self.refinement = nn.Sequential(*[AttBlock(dim, f, bias) for _ in range(num_refinement_blocks)])
        self.fuse2 = Fuse(dim * 2)
        self.fuse1 = Fuse(dim)
        self.output = nn.Conv2d(dim, 3, 3, padding=1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = self.pad(inp, self.mult)
        e1, e2, e3 = self.encode(inp)
        x = self.decoder_level2(self.fuse2(self.up3_2(self.decoder_level3(e3)), e2))
        x = self.decoder_level1(self.fuse1(self.up2_1(x), e1))
        x = self.output(self.refinement(x)) + inp
        return x[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (BioIR5D.ckpt: Lightning "state_dict", the network under "net.") or a plain state dict
    -> the state dict of BioIR (same names, nothing folded)."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: v.float().contiguous() for k, v in sd.items()}
