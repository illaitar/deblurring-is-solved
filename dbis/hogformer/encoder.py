"""The encoder of HOGformer: patch embedding, the three encoder levels with their input-image skips, and the latent
level. The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.sampling import Downsample, OverlapPatchEmbed, SkipPatchEmbed
from .blocks.transformer import TransformerBlock


def stage(dim, n, heads, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, ln) for _ in range(n)])


class HOGformerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, latent)], for the input
    replicate-padded to a multiple of 16 as the benchmark pads it."""
    mult = 16

    def __init__(self, dim=36, num_blocks=(4, 4, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.667, bias=False,
                 LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = stage(dim, num_blocks[0], heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = stage(dim * 2, num_blocks[1], heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = stage(dim * 4, num_blocks[2], heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = stage(dim * 8, num_blocks[3], heads[3], *a)
        self.skip_patch_embed1 = SkipPatchEmbed(3, 3)
        self.skip_patch_embed2 = SkipPatchEmbed(3, 3)
        self.skip_patch_embed3 = SkipPatchEmbed(3, 3)
        self.reduce_chan_level_1 = nn.Conv2d(dim * 2 + 3, dim * 2, kernel_size=1, bias=bias)
        self.reduce_chan_level_2 = nn.Conv2d(dim * 4 + 3, dim * 4, kernel_size=1, bias=bias)
        self.reduce_chan_level_3 = nn.Conv2d(dim * 8 + 3, dim * 8, kernel_size=1, bias=bias)
        self.feature_info = [{"num_chs": dim * 2 ** i, "reduction": 2 ** i, "module": m} for i, m in
                             enumerate(("encoder_level1", "encoder_level2", "encoder_level3", "latent"))]

    def encode(self, inp):
        """inp already padded to a multiple of 16."""
        e1 = self.encoder_level1(self.patch_embed(inp))
        s1 = self.skip_patch_embed1(inp)
        e2 = self.encoder_level2(self.reduce_chan_level_1(torch.cat([self.down1_2(e1), s1], 1)))
        s2 = self.skip_patch_embed2(s1)
        e3 = self.encoder_level3(self.reduce_chan_level_2(torch.cat([self.down2_3(e2), s2], 1)))
        s3 = self.skip_patch_embed3(s2)
        lat = self.latent(self.reduce_chan_level_3(torch.cat([self.down3_4(e3), s3], 1)))
        return [e1, e2, e3, lat]

    @staticmethod
    def pad(x, mult):
        h, w = x.shape[-2:]
        ph, pw = -h % mult, -w % mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x):
        return self.encode(self.pad(x, self.mult))
