"""The full network of BaryIR: BaryIR (the encoder of encoder.py, the barycenter latent and the two-branch decoder;
restore() of dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/baryir/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import TransformerBlock, Upsample
from .encoder import BaryIREncoder

UNUSED = ("chnl_reduce1.", "chnl_reduce2.", "chnl_reduce3.",
          "reduce_noise_channel_1.", "reduce_noise_channel_2.", "reduce_noise_channel_3.")


class BaryIR(Restorer, BaryIREncoder):
    """BaryNet(decoder=True) of the authors (model_bary.py), the all-in-one 5D release. forward(x [B, 3, H, W] in
    [0, 1]) -> the restored image (the first of the authors' four outputs; forward_all gives all four), replicate-padded
    to a multiple of 8 inside and cropped back (the benchmark's protocol; the authors' tester crops to 8)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias"):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)

        def blk(d, h):
            return TransformerBlock(d, h, ffn_expansion_factor, bias, LayerNorm_type)

        def tb(d, h, n):
            return nn.Sequential(*[blk(d, h) for _ in range(n)])

        c1 = nn.Conv2d
        self.barylatent = tb(dim * 8, heads[3], num_blocks[3])
        self.up4_3 = Upsample(dim * 4)
        self.reduce_chan_level3 = c1(dim * 2 + 192, dim * 4, 1, bias=bias)
        self.noise_level3 = blk(dim * 4 + 192 * 3, heads[2])
        self.reduce_noise_level3 = c1(dim * 4 + 192 * 3, dim * 4, 1, bias=bias)
        self.decoder_level3 = tb(dim * 4, heads[2], num_blocks[2])
        self.resup4_3 = Upsample(dim * 8)
        self.resreduce_chan_level3 = c1(dim * 4, dim * 4, 1, bias=bias)
        self.resreduce_noise_level3 = c1(dim * 4 + 192, dim * 8, 1, bias=bias)
        self.resdecoder_level3 = tb(dim * 4, heads[2], num_blocks[2])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = c1(dim * 4, dim * 2, 1, bias=bias)
        self.noise_level2 = blk(dim * 4, heads[2])
        self.reduce_noise_level2 = c1(dim * 4, dim * 4, 1, bias=bias)
        self.decoder_level2 = tb(dim * 2, heads[1], num_blocks[1])
        self.resup3_2 = Upsample(dim * 4)
        self.resreduce_chan_level2 = c1(dim * 2, dim * 2, 1, bias=bias)
        self.resreduce_noise_level2 = c1(dim * 4, dim * 4, 1, bias=bias)
        self.resdecoder_level2 = tb(dim * 2, heads[1], num_blocks[1])
        self.up2_1 = Upsample(dim * 2)
        self.resup2_1 = Upsample(dim * 2)
        self.noise_level1 = blk(dim * 2, heads[2])
        self.reduce_noise_level1 = c1(dim * 2, dim * 2, 1, bias=bias)
        self.resreduce_noise_level1 = c1(dim * 2, dim * 2, 1, bias=bias)
        self.decoder_level1 = tb(dim * 2, heads[0], num_blocks[0])
        self.refinement = tb(dim * 2, heads[0], num_refinement_blocks)
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=bias)

    def forward_all(self, inp_img):
        """The authors' forward on an input already padded to 8: (image, source latent, bary latent, residual)."""
        e1, e2, e3, src = self.encode(inp_img)
        bary = self.LN(self.barylatent(src))
        res = src - bary
        latent = self.reduce_noise_level3(self.noise_level3(torch.cat([bary, res], 1)))
        r = self.resreduce_noise_level3(res)
        d3, r3 = self.up4_3(latent), self.resup4_3(r)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([d3, e3 + 0.8 * r3], 1)))
        r3 = self.resdecoder_level3(self.resreduce_chan_level3(r3))
        d3 = self.reduce_noise_level2(self.noise_level2(d3))
        r3 = self.resreduce_noise_level2(r3)
        d2, r2 = self.up3_2(d3), self.resup3_2(r3)
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([d2, e2 + 0.8 * r2], 1)))
        r2 = self.resdecoder_level2(self.resreduce_chan_level2(r2))
        d2 = self.reduce_noise_level1(self.noise_level1(d2))
        r2 = self.resreduce_noise_level1(r2)
        d1, r1 = self.up2_1(d2), self.resup2_1(r2)
        d1 = self.decoder_level1(torch.cat([d1, e1 + 0.8 * r1], 1))
        out = self.output(self.refinement(d1)) + inp_img
        return out, src, bary, res

    def forward(self, inp):
        h, w = inp.shape[-2:]
        return self.forward_all(self.pad(inp))[0][..., :h, :w]

    def train_forward(self, x):
        return self(x)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp32"}


def fold(sd):
    """The authors' checkpoint (the state_dict of the pickled BaryNet module, key "BaryIR" of
    model_allBaryNet__61_1.0_5D.pt) -> the state dict of BaryIR: the same names and tensors, minus the six 1x1 convs
    the authors define but never call (chnl_reduce1-3, reduce_noise_channel_1-3)."""
    if "BaryIR" in sd and not torch.is_tensor(sd["BaryIR"]):
        sd = sd["BaryIR"]
        sd = sd.state_dict() if hasattr(sd, "state_dict") else sd
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    return {k: v.float().contiguous() for k, v in sd.items() if not k.startswith(UNUSED)}
