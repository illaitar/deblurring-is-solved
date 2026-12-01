"""The encoder of ShuffleFormer: the input projection, the four encoder layers with their downsamplings and the
bottleneck layer (`conv`). The full network (net.py) subclasses it, so the modules keep the authors' names."""
import random

import torch.nn as nn
import torch.nn.functional as F

from .blocks.sampling import Downsample, InputProj
from .blocks.shuffle import BasicShuffleBlock, BasicShuffleLayer


class ShuffleFormerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [32 ch at 1, 64 at 1/2, 128 at 1/4, 256 at 1/8, 512 at 1/16 (bottleneck)]
    as (B, C, h, w) maps, for the input replicate-padded to a multiple of 128 (as the benchmark pads). Defaults: the
    authors' ShuffleFormer_B (utils.get_arch)."""
    pad_mult = 128

    def __init__(self, img_size=128, dd_in=3, embed_dim=32, depths=(1, 2, 8, 8, 2, 8, 8, 2, 1),
                 num_heads=(1, 2, 4, 8, 16, 16, 8, 4, 2), win_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 repeat=16, seed=0, **_):
        super().__init__()
        self.dd_in, self.seed = dd_in, seed
        self.input_proj = InputProj(dd_in, embed_dim)

        def layer(i, dim, level):
            r = img_size // 2 ** level
            return BasicShuffleLayer(dim, (r, r), depths[i], num_heads[i], win_size, mlp_ratio, qkv_bias, qk_scale,
                                     repeat=repeat)
        info = []
        for i in range(4):
            setattr(self, f"encoderlayer_{i}", layer(i, embed_dim * 2 ** i, i))
            setattr(self, f"dowsample_{i}", Downsample(embed_dim * 2 ** i, embed_dim * 2 ** (i + 1)))
            info.append({"num_chs": embed_dim * 2 ** i, "reduction": 2 ** i, "module": f"encoderlayer_{i}"})
        self.conv = layer(4, embed_dim * 16, 4)
        info.append({"num_chs": embed_dim * 16, "reduction": 16, "module": "conv"})
        self.feature_info = info
        self._layer = layer
        self.reseed()

    # ---------------------------------------------------------------- the random shuffles
    def reseed(self, seed=None):
        """One random.Random(seed) for all shuffle blocks, in forward order: random.seed(seed) of the benchmark
        before every frame gives the same permutations."""
        rng = random.Random(self.seed if seed is None else seed)
        for m in self.modules():
            if isinstance(m, BasicShuffleBlock):
                m.rng = rng

    def pad(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.pad_mult, -w % self.pad_mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

    def encode(self, x):
        """x padded -> (skip tokens of the four encoder layers, bottleneck tokens, map sizes per level)."""
        H, W = x.shape[-2:]
        hws = [(H >> i, W >> i) for i in range(5)]
        y = self.input_proj(x)
        skips = []
        for i in range(4):
            y = getattr(self, f"encoderlayer_{i}")(y, hws[i])
            skips.append(y)
            y = getattr(self, f"dowsample_{i}")(y, hws[i])
        return skips, self.conv(y, hws[4]), hws

    def forward(self, x):
        skips, mid, hws = self.encode(self.pad(x))
        B = x.shape[0]
        return [t.transpose(1, 2).reshape(B, -1, *hw) for t, hw in zip(skips + [mid], hws)]
