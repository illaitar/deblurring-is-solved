"""The encoder of DA-RCOT's MRCNet (the image branch): patch embedding, encoder levels 1-3 and the latent level, with the
authors' module names (patch_embed, encoder_level1..3, down1_2, down2_3, down3_4, latent)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.restormer import Downsample, OverlapPatchEmbed, TransformerBlock


def _level(dim, n, heads, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, ln) for _ in range(n)])


class DARCOTEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (48 ch), 1/2 (96), 1/4 (192), 1/8 (384, after the latent blocks)] for
    the input replicate-padded to a multiple of 8 (as the benchmark pads)."""
    mult = 8

    def __init__(self, inp_channels=3, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66,
                 bias=False, LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = _level(dim, num_blocks[0], heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(dim * 2, num_blocks[1], heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(dim * 4, num_blocks[2], heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _level(dim * 8, num_blocks[3], heads[3], *a)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def encode(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        x4 = self.down3_4(e3)
        return e1, e2, e3, x4

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        e1, e2, e3, x4 = self.encode(x)
        return [e1, e2, e3, self.latent(x4)]
