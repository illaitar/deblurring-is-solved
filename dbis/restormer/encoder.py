"""The encoder of Restormer: patch embedding, encoder levels 1-3 and the latent level. The full network (net.py)
subclasses it, so the weights keep the authors' names (patch_embed, encoder_level1, down1_2, ..., latent)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.resize import Downsample, OverlapPatchEmbed
from .blocks.transformer import TransformerBlock


def stage(dim, heads, n, ffn, bias, bias_free, eps, attn):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, bias_free, eps, attn) for _ in range(n)])


class RestormerEncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> [1/1 (dim), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, the latent)] for the input padded
    (replicate) to a multiple of 8."""
    mult = 8

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False,
                 bias_free=False, eps=1e-5, attn="softmax", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, bias_free, eps, attn)
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = stage(dim, heads[0], num_blocks[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = stage(dim * 2, heads[1], num_blocks[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = stage(dim * 4, heads[2], num_blocks[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = stage(dim * 8, heads[3], num_blocks[3], *a)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def encode(self, x):
        e1 = self.encoder_level1(self.patch_embed(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
