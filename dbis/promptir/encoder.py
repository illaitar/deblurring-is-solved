"""The encoder of PromptIR: patch embedding, the three encoder levels and the latent blocks at 1/8. The full network
(net.py, PromptIR) subclasses it, so its modules keep the authors' names in the weights."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.resample import Downsample, OverlapPatchEmbed
from .blocks.transformer import TransformerBlock


def _level(n, dim, heads, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, ln) for _ in range(n)])


class PromptIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, after latent)],
    for the input replicate-padded to a multiple of 8 (as the benchmark pads)."""
    mult = 8

    def __init__(self, inp_channels=3, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = _level(num_blocks[0], dim, heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(num_blocks[1], dim * 2, heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(num_blocks[2], dim * 4, heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _level(num_blocks[3], dim * 8, heads[3], *a)
        self.feature_info = [{"num_chs": dim * 2 ** i, "reduction": 2 ** i, "module": m} for i, m in
                             enumerate(("encoder_level1", "encoder_level2", "encoder_level3", "latent"))]

    def encode(self, inp):
        """inp already padded to a multiple of 8."""
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
