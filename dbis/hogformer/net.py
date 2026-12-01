"""The full network of HOGformer: HOGformer (the encoder of encoder.py, then the decoder and refinement; restore() of
dbis/restore.py) and fold() (the authors' Lightning checkpoint -> our state dict). See dbis/hogformer/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.sampling import Upsample
from .encoder import HOGformerEncoder, stage


class HOGformer(Restorer, HOGformerEncoder):
    """Restormer-style U-Net of HOG-guided transformer blocks (its first half: HOGformerEncoder). Defaults: the
    authors' five-task (all-in-one) model, dim 36, blocks 4, 4, 6, 8, refinement 4.
    forward(x): [B, 3, H, W] in [0, 1], any H, W (replicate-padded to a multiple of 16 inside, as the benchmark
    adapter pads, cropped back). restore() preset: whole frame, batch 1, fp16 autocast (the leaderboard run)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, dim=36, num_blocks=(4, 4, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.667, bias=False, LayerNorm_type="WithBias"):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = stage(dim * 4, num_blocks[2], heads[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = stage(dim * 2, num_blocks[1], heads[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = stage(dim * 2, num_blocks[0], heads[0], *a)
        self.refinement = stage(dim * 2, num_refinement_blocks, heads[0], *a)
        self.output = nn.Conv2d(dim * 2, 3, kernel_size=3, stride=1, padding=1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = self.pad(inp, self.mult)
        e1, e2, e3, lat = self.encode(inp)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.refinement(self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1)))
        return (self.output(d1) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict -> ours: a Lightning checkpoint ({"state_dict": {"net.*", "cri_HOGloss.*"}}) or its
    network part; only the "net." prefix is removed and the HOG-loss buffers dropped. Weights unchanged (float32)."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: v.float().contiguous() for k, v in sd.items()}
