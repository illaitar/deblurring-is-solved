"""The full network of AdaIR (encoder.py, then the decoder with the three frequency blocks) and fold()
(the authors' Lightning checkpoint -> the state dict of AdaIR). See dbis/adair/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.frequency import FreModule
from .blocks.transformer import Upsample
from .encoder import AdaIREncoder, stage


class AdaIR(Restorer, AdaIREncoder):
    """Restormer U-Net with frequency mining and modulation (fre1-3) in the decoder. Defaults: the released all-in-one
    model (dim 48, blocks 4, 6, 6, 8, refinement 4, decoder=True). forward(x): [B, 3, H, W] in [0, 1], replicate-padded
    to 16 inside and cropped back, no clamp. restore() defaults: whole frame, batch 1, float32 (the benchmark preset;
    float16 overflows to NaN)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock", "FreModule")

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", decoder=True):
        super().__init__(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.decoder = decoder
        if decoder:
            self.fre1 = FreModule(dim * 8, heads[2], bias)
            self.fre2 = FreModule(dim * 4, heads[2], bias)
            self.fre3 = FreModule(dim * 2, heads[2], bias)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = stage(dim * 4, heads[2], num_blocks[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = stage(dim * 2, heads[1], num_blocks[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = stage(dim * 2, heads[0], num_blocks[0], *a)
        self.refinement = stage(dim * 2, heads[0], num_refinement_blocks, *a)
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp32"}

    def forward(self, x):
        h, w = x.shape[-2:]
        inp = self.pad(x)
        e1, e2, e3, lat = self.encode(inp)
        if self.decoder:
            lat = self.fre1(inp, lat)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        if self.decoder:
            d3 = self.fre2(inp, d3)
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        if self.decoder:
            d2 = self.fre3(inp, d2)
        d1 = self.refinement(self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1)))
        return (self.output(d1) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (Lightning "state_dict" with the network under "net.", or that dict already unpacked)
    -> the state dict of AdaIR: the same names, no arithmetic."""
    if "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: v.float().contiguous() for k, v in sd.items()}
