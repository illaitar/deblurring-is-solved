"""The full network of DA-RCOT: MRCNet(decoder=True), the two-pass residual-conditioned Restormer of the 5D all-in-one
release (model_res.py), and fold() (the authors' state dict -> ours: the identity, the names are the authors')."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.restormer import Downsample, OverlapPatchEmbed, TransformerBlock, Upsample
from .encoder import DARCOTEncoder, _level


class DARCOT(Restorer, DARCOTEncoder):
    """MRCNet: pass 1 restores the frame, pass 2 encodes the residual (input - pass 1) and conditions the latent and the
    decoder levels 3 and 2 of a second image pass on it (weight 0.8). forward(x [B, 3, H, W] in [0, 1]) replicate-pads
    to a multiple of 8 (the benchmark's pad; the authors' tester crops to 8) and crops back; returns the restored frame
    (the authors' first output). Modules the authors build but never use (res_patch_embed, chnl_reduce*,
    reduce_noise_channel_*, resup2_1, resdecoder_level1) are kept so their checkpoint loads strictly.
    Defaults of restore: whole frame, batch 1, fp16 autocast (the leaderboard's precision)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias"):
        super().__init__(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        d2, d4, d8 = dim * 2, dim * 4, dim * 8
        self.res_patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.chnl_reduce1 = nn.Conv2d(64, 64, 1, bias=bias)
        self.chnl_reduce2 = nn.Conv2d(128, 128, 1, bias=bias)
        self.chnl_reduce3 = nn.Conv2d(320, 256, 1, bias=bias)
        self.reduce_noise_channel_1 = nn.Conv2d(dim + 64, dim, 1, bias=bias)
        self.resencoder_level1 = _level(dim, num_blocks[0], heads[0], *a)
        self.resdown1_2 = Downsample(dim)
        self.reduce_noise_channel_2 = nn.Conv2d(d2 + 128, d2, 1, bias=bias)
        self.resencoder_level2 = _level(d2, num_blocks[1], heads[1], *a)
        self.resdown2_3 = Downsample(d2)
        self.reduce_noise_channel_3 = nn.Conv2d(d4 + 256, d4, 1, bias=bias)
        self.resencoder_level3 = _level(d4, num_blocks[2], heads[2], *a)
        self.resdown3_4 = Downsample(d4)
        self.reslatent = _level(d8, num_blocks[3], heads[3], *a)

        self.up4_3 = Upsample(d4)
        self.resup4_3 = Upsample(d4)
        self.reduce_chan_level3 = nn.Conv2d(d2 + 192, d4, 1, bias=bias)
        self.resreduce_chan_level3 = nn.Conv2d(d2 + 192, d4, 1, bias=bias)
        self.noise_level3 = TransformerBlock(d4 + 192, heads[2], *a)
        self.resnoise_level3 = TransformerBlock(d4 + 192, heads[2], *a)
        self.reduce_noise_level3 = nn.Conv2d(d4 + 192, d4, 1, bias=bias)
        self.resreduce_noise_level3 = nn.Conv2d(d4 + 192, d4, 1, bias=bias)
        self.decoder_level3 = _level(d4, num_blocks[2], heads[2], *a)
        self.resdecoder_level3 = _level(d4, num_blocks[2], heads[2], *a)

        self.up3_2 = Upsample(d4)
        self.reduce_chan_level2 = nn.Conv2d(d4, d2, 1, bias=bias)
        self.resup3_2 = Upsample(d4)
        self.resreduce_chan_level2 = nn.Conv2d(d4, d2, 1, bias=bias)
        self.noise_level2 = TransformerBlock(d2 * 2, heads[2], *a)
        self.reduce_noise_level2 = nn.Conv2d(d2 * 2, d4, 1, bias=bias)
        self.decoder_level2 = _level(d2, num_blocks[1], heads[1], *a)
        self.resdecoder_level2 = _level(d2, num_blocks[1], heads[1], *a)
        self.up2_1 = Upsample(d2)
        self.resup2_1 = Upsample(d2)
        self.noise_level1 = TransformerBlock(d2, heads[2], *a)
        self.reduce_noise_level1 = nn.Conv2d(d2, d2, 1, bias=bias)
        self.decoder_level1 = _level(d2, num_blocks[0], heads[0], *a)
        self.resdecoder_level1 = _level(d2, num_blocks[0], heads[0], *a)
        self.refinement = _level(d2, num_refinement_blocks, heads[0], *a)
        self.output = nn.Conv2d(d2, out_channels, 3, 1, 1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}

    def _decode(self, latent, e1, e2, e3, inp, r3=None, r2=None):
        """Image decoder; r3, r2: the residual branch's decoder features (pass 2)."""
        x = self.reduce_chan_level3(torch.cat([self.up4_3(latent), e3], 1))
        x = self.decoder_level3(x)
        x = self.reduce_noise_level2(self.noise_level2(x if r3 is None else x + 0.8 * r3))
        x = self.reduce_chan_level2(torch.cat([self.up3_2(x), e2], 1))
        x = self.decoder_level2(x)
        x = self.reduce_noise_level1(self.noise_level1(x if r2 is None else x + 0.8 * r2))
        x = self.decoder_level1(torch.cat([self.up2_1(x), e1], 1))
        return self.output(self.refinement(x)) + inp

    def _forward(self, inp):
        e1, e2, e3, x4 = self.encode(inp)
        latent = self.latent(x4)
        out1 = self._decode(self.reduce_noise_level3(self.noise_level3(latent)), e1, e2, e3, inp)
        res = inp - out1
        # residual branch (the authors reuse patch_embed, down3_4, up3_2, reduce_chan_level2, decoder_level2 here)
        r1 = self.resencoder_level1(self.patch_embed(res))
        r2 = self.resencoder_level2(self.resdown1_2(r1))
        r3 = self.resencoder_level3(self.resdown2_3(r2))
        rl = self.reslatent(self.down3_4(r3))
        latent = self.latent(x4) + 0.8 * rl
        latent = self.reduce_noise_level3(self.noise_level3(latent))
        rl = self.resreduce_noise_level3(self.resnoise_level3(rl))
        rd3 = self.resdecoder_level3(self.resreduce_chan_level3(torch.cat([self.resup4_3(rl), r3], 1)))
        rd2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(rd3), r2], 1)))
        return self._decode(latent, e1, e2, e3, inp, rd3, rd2)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return self._forward(x)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (torch.load(ckpt)["Tnet"].state_dict(), the checkpoint pickles the whole MRCNet) ->
    ours: the same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
