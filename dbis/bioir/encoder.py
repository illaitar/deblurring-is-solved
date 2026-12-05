"""The encoder of BioIR: patch embedding and the three encoder levels (features at 1, 1/2, 1/4). The full network
(net.py) subclasses it, so its modules keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.attblock import AttBlock
from .blocks.resize import Downsample


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class BioIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim, encoder_level3)], for the input
    replicate-padded to a multiple of 16 as the benchmark pads it."""
    mult = 16

    def __init__(self, dim=48, num_blocks=(6, 6, 14), ffn_expansion_factor=3, bias=False, mult=16, **_):
        super().__init__()
        self.mult = mult         # replicate padding multiple (UniMotionDeblur: 8, as its benchmark adapter pads)
        f = ffn_expansion_factor
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = nn.Sequential(*[AttBlock(dim, f, bias) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[AttBlock(dim * 2, f, bias) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(*[AttBlock(dim * 4, f, bias) for _ in range(num_blocks[2])])
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"}]

    def encode(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3]

    @staticmethod
    def pad(x, mult):
        h, w = x.shape[-2:]
        ph, pw = -h % mult, -w % mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x):
        return self.encode(self.pad(x, self.mult))
