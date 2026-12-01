"""The encoder of MIRAGE: patch embedding, the three encoder levels and the latent level. The full network (net.py)
subclasses it, so its modules keep the authors' names (patch_embed, encoder_level1..3, down1_2, down2_3, down3_4,
latent)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Downsample, OverlapPatchEmbed, stage


class MIRAGEEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, after the latent
    blocks)] for the input replicate-padded to a multiple of 16 (as the benchmark pads it)."""
    mult = 16

    def __init__(self, dim=30, num_blocks=(3, 5, 5, 7), heads=(1, 2, 4, 8), ffn_expansion_factor=2, bias=False,
                 LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = stage(num_blocks[0], dim, heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = stage(num_blocks[1], dim * 2, heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = stage(num_blocks[2], dim * 4, heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = stage(num_blocks[3], dim * 8, heads[3], *a)
        self.feature_info = [
            {"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
            {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
            {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
            {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def encode(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    @staticmethod
    def pad(x, mult=16):
        h, w = x.shape[-2:]
        ph, pw = -h % mult, -w % mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x):
        return self.encode(self.pad(x, self.mult))
