"""The encoder of StarIR: patch embedding and the three encoder levels. The full network (net.py) subclasses it, so
the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.resize import Downsample, OverlapPatchEmbed
from .blocks.starblock import StarBlock


class StarIREncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> [1/1 (dim), 1/2 (2 dim), 1/4 (4 dim)] for the input replicate-padded to a multiple
    of 32. fast / cells: the dbisf path of the blocks (blocks/fast.py)."""
    mult = 32

    def __init__(self, dim=48, num_blocks=(7, 8, 15), ffn_expansion_factor=3, bias=False, basesize=None, fast=False,
                 cells=False, **_):
        super().__init__()

        def blk(c):
            return StarBlock(c, ffn_expansion_factor, bias, basesize=basesize, fast=fast, cells=cells)
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = nn.Sequential(*[blk(dim) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[blk(dim * 2) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(*[blk(dim * 4) for _ in range(num_blocks[2])])
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"}]

    def encode(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        return [e1, e2, self.encoder_level3(self.down2_3(e2))]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
