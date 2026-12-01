"""The encoder of RAM++ (RestormerRFR): patch embedding, the three Restormer encoder levels and the latent blocks. The
full network (net.py, RAMPlus) subclasses it, so the modules keep the authors' names (patch_embed, encoder_level1..3,
down1_2, down2_3, down3_4, latent). The DINOv2 branch is not part of it (it enters only in the decoder)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.restormer import Downsample, OverlapPatchEmbed, TransformerBlock


def _level(n, dim, heads, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, ln) for _ in range(n)])


class RAMPlusEncoder(nn.Module):
    """forward(x [B, 3, H, W], ImageNet-normalised as the network takes it) -> [1/1 (48 ch), 1/2 (96), 1/4 (192),
    1/8 (384, after the latent blocks)], for the input reflect-padded to a multiple of 16 as the network pads it."""

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False,
                 LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = _level(num_blocks[0], dim, heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(num_blocks[1], dim * 2, heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(num_blocks[2], dim * 4, heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _level(num_blocks[3], dim * 8, heads[3], *a)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]
        self.mult = 16

    @staticmethod
    def check_image_size(x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, (16 - w % 16) % 16, 0, (16 - h % 16) % 16), "reflect")

    def encode(self, inp):
        """inp already padded to a multiple of 16."""
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        return self.encode(self.check_image_size(x))
