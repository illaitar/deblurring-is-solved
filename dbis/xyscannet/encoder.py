"""The encoder of XYScanNetP: patch embedding and the three encoder levels (feed-forward-only Strip_VSSBs). The full
network (net.py) subclasses it, so the weights keep the authors' names (patch_embed, encoder_level1..3, down1_2, down2_3)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.strip_vssb import Downsample, OverlapPatchEmbed, Strip_VSSB


def _level(dim, n, ssm, v, f, bias):
    return nn.Sequential(*[Strip_VSSB(dim, v, f, bias, ssm) for _ in range(n)])


class XYScanNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim)] features of the input shifted by
    -0.5 and replicate-padded to a multiple of 4, as the network runs it."""
    mult = 4

    def __init__(self, dim=144, num_blocks=(3, 3, 6), vssm_expansion_factor=1, ffn_expansion_factor=1, bias=False, **_):
        super().__init__()
        v, f = vssm_expansion_factor, ffn_expansion_factor
        self.patch_embed = OverlapPatchEmbed(3, dim, bias)
        self.encoder_level1 = _level(dim, num_blocks[0], False, v, f, bias)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(dim * 2, num_blocks[1], False, v, f, bias)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(dim * 4, num_blocks[2], False, v, f, bias)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"}]

    def encode(self, inp):
        """inp: the shifted, padded input."""
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3]

    def prep(self, x):
        h, w = x.shape[-2:]
        x = x - 0.5
        if h % self.mult or w % self.mult:
            x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return x

    def forward(self, x):
        return self.encode(self.prep(x))
