"""The encoder of EVSSM: patch_embed, encoder_level1..3 and the two downsamplings. The full network (net.py, EVSSM)
subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.evs import EVS, orient
from .blocks.resize import Downsample


def level(dim, n, patch, windows="block"):
    seq = nn.Sequential()
    for i in range(n):
        seq.add_module(f"block{i}", EVS(dim, 3, False, idx=i, patch=patch, windows=windows))
    return seq


class EVSSMEncoder(nn.Module):
    """forward(x [1, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim)] for the input replicate-padded to
    a multiple of 8, turned back to the input's orientation (inside, the blocks leave maps transposed or flipped).
    patch: the window of level 1 (levels 2 and 3: patch / 2, patch / 4); windows: "block" (the authors' release,
    patch 384) or "scan" (the UniMotionDeblur release, patch 256), see blocks/evs.py."""

    def __init__(self, dim=48, num_blocks=(6, 6, 12), patch=384, windows="block", **_):
        super().__init__()
        if windows not in ("block", "scan"):
            raise ValueError(f"windows: 'block' or 'scan', not {windows!r}")
        self.num_blocks = tuple(num_blocks)
        self.patch, self.windows = patch, windows
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 3, 1, 1, bias=False)
        self.encoder_level1 = level(dim, num_blocks[0], patch, windows)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = level(dim * 2, num_blocks[1], patch // 2, windows)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = level(dim * 4, num_blocks[2], patch // 4, windows)
        self.feature_info = [{"num_chs": dim * 2 ** s, "reduction": 2 ** s, "module": f"encoder_level{s + 1}"}
                             for s in range(3)]
        self.mult = 8

    def encode(self, x):
        """x already padded; features as the blocks leave them (not re-oriented)."""
        e1 = self.encoder_level1(self.patch_embed.proj(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        return [e1, e2, self.encoder_level3(self.down2_3(e2))]

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        feats, out, n = self.encode(x), [], 0
        for f, k in zip(feats, self.num_blocks):
            n += k
            out.append(orient(f, n))
        return out
