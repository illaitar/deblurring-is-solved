"""The encoder of LoFormer: patch embedding, the three encoder stages with their downsamplings and the middle blocks.
The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.block import LoBlock
from .blocks.resize import Downsample


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=True):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class LoFormerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, after the middle
    blocks)] for the input padded as the network pads it (replicate to a multiple of 8, as the benchmark adapter).
    ln_eps: the LayerNorm epsilon (the authors' release 1e-5, the UniMotionDeblur release 1e-6)."""

    def __init__(self, dim=48, enc_blk_nums=(1, 2, 6), middle_blk_num=9, heads_enc=(1, 2, 4), heads_mid=8,
                 window_size=8, ffn_expansion_factor=2.66, bias=True, ln_eps=1e-5, **_):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(3, dim, False)       # the authors leave its bias off
        self.encoders, self.downs = nn.ModuleList(), nn.ModuleList()
        chan, info = dim, []
        for j, n in enumerate(enc_blk_nums):
            self.encoders.append(nn.Sequential(*[LoBlock(chan, heads_enc[j], ffn_expansion_factor, bias, window_size,
                                                         ln_eps) for _ in range(n)]))
            self.downs.append(Downsample(chan))
            info.append({"num_chs": chan, "reduction": 2 ** j, "module": f"encoders.{j}"})
            chan *= 2
        self.middle_blks = nn.Sequential(*[LoBlock(chan, heads_mid, ffn_expansion_factor, bias, window_size, ln_eps)
                                           for _ in range(middle_blk_num)])
        info.append({"num_chs": chan, "reduction": 2 ** len(enc_blk_nums), "module": "middle_blks"})
        self.feature_info = info
        self.mult = 2 ** len(enc_blk_nums)

    def pad(self, x):
        """Replicate-pad to a multiple of 8 (the benchmark adapter), then the authors' own reflect pad to
        2 ** stages (a no-op after that)."""
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate")
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="reflect")

    def encode(self, inp):
        x = self.patch_embed(inp)
        feats = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]

    def forward(self, x):
        return self.encode(self.pad(x))
