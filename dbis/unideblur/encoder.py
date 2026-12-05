"""The encoder of UniDeblur: patch embedding and the three encoder levels (features at 1, 1/2, 1/4). The full network
(net.py) subclasses it, so its modules keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.bioblock import BioBlock
from .blocks.evsblock import EVSBlock, orient
from .blocks.resize import Downsample, OverlapPatchEmbed

# the two sizes of the release (training logs): blocks per level and the block of the U-Net
SIZES = {"B": {"num_blocks": (1, 4, 12), "block": "BioBlock"},
         "L": {"num_blocks": (6, 6, 12), "block": "EVSBlock"}}


def level(size, dim, n):
    seq = nn.Sequential()
    for i in range(n):
        seq.add_module(f"block{i}", BioBlock(dim, 3) if size == "B" else EVSBlock(dim, 3, idx=i))
    return seq


class UniDeblurEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim, encoder_level3, before the kernel
    branch)] for the input replicate-padded to a multiple of 8, as the benchmark pads it. UniDeblur-L: turned back to
    the input's orientation (inside, the EVSBlocks leave the 1/1 map anti-transposed)."""
    mult = 8

    def __init__(self, size="B", dim=48, **_):
        super().__init__()
        if size not in SIZES:
            raise ValueError(f"size: 'B' or 'L', not {size!r}")
        self.size = size
        self.num_blocks = SIZES[size]["num_blocks"]
        nb = self.num_blocks
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = level(size, dim, nb[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = level(size, dim * 2, nb[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = level(size, dim * 4, nb[2])
        self.feature_info = [{"num_chs": dim * 2 ** s, "reduction": 2 ** s, "module": f"encoder_level{s + 1}"}
                             for s in range(3)]

    def encode(self, inp):
        """inp already padded; features as the blocks leave them (UniDeblur-L: not re-oriented)."""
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
        feats = self.encode(self.pad(x, self.mult))
        if self.size == "B":
            return feats
        out, n = [], 0
        for f, k in zip(feats, self.num_blocks):
            n += k
            out.append(orient(f, n))
        return out
