"""The full network of VLU-Net: VLUNet (the encoder of encoder.py, then the decoder; restore() of dbis/restore.py)
and fold() (the authors' Lightning checkpoint -> the state dict of VLUNet). See dbis/vlunet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.restormer import Upsample
from .blocks.unfolding import DUN_BaseBlock
from .encoder import VLUNetEncoder


class VLUNet(Restorer, VLUNetEncoder):
    """VLU-Net (de_dim 7: the five-task NHRBL release). forward(x) takes [B, 3, H, W] in [0, 1], any H, W
    (replicate-padded to a multiple of 16 inside, as the benchmark adapter pads, and cropped back); the CLIP
    degradation vector is computed from each padded frame. Defaults of restore: whole frame, batch 1, fp16 autocast
    (the benchmark's precision for this method)."""
    kind = "image"
    precision = "fp16"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, de_dim=7, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66):
        super().__init__(de_dim, dim, num_blocks, num_refinement_blocks, heads, ffn_expansion_factor)
        e = ffn_expansion_factor
        self.up4_3 = Upsample(dim * 8)
        self.up4_3_i = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.reduce_chan_level3_img = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.decoder_level3 = DUN_BaseBlock(de_dim, 3, num_blocks[2], dim * 4, heads[2], e)
        self.up3_2 = Upsample(dim * 4)
        self.up3_2_i = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.reduce_chan_level2_img = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.decoder_level2 = DUN_BaseBlock(de_dim, 2, num_blocks[1], dim * 2, heads[1], e)
        self.up2_1 = Upsample(dim * 2)
        self.up2_1_i = Upsample(dim * 2)
        self.decoder_level1 = DUN_BaseBlock(de_dim, 1, num_blocks[0], dim * 2, heads[0], e)
        self.refinement = DUN_BaseBlock(de_dim, 1, num_refinement_blocks, dim * 2, heads[0], e)
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=False)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        (o1, o2, o3, lat), (i1, i2, i3, il), deg = self.encode(inp)
        x = self.reduce_chan_level3(torch.cat([self.up4_3(lat), o3], 1))
        im = self.reduce_chan_level3_img(torch.cat([self.up4_3_i(il), i3], 1))
        x, im = self.decoder_level3(x, im, deg)
        x = self.reduce_chan_level2(torch.cat([self.up3_2(x), o2], 1))
        im = self.reduce_chan_level2_img(torch.cat([self.up3_2_i(im), i2], 1))
        x, im = self.decoder_level2(x, im, deg)
        x = torch.cat([self.up2_1(x), o1], 1)
        im = torch.cat([self.up2_1_i(im), i1], 1)
        x, im = self.decoder_level1(x, im, deg)
        x, _ = self.refinement(x, im, deg)
        return (self.output(x) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' Lightning checkpoint (its "state_dict", or the whole dict) -> the state dict of VLUNet: "net."
    stripped from the restoration network, the CLIP image tower and adapter kept under model_degradation.
    ad_imageEncoder; the text tower, its adapter and logit_scale (unused at test time) dropped. No arithmetic."""
    sd = sd.get("state_dict", sd)
    keep = "model_degradation.ad_imageEncoder."
    out = {}
    for k, v in sd.items():
        if k.startswith("net."):
            out[k[4:]] = v
        elif k.startswith(keep + "adapter.") or k.startswith(keep + "clip_model.visual."):
            out[k] = v
    return {k: v.float().contiguous() for k, v in out.items()}
