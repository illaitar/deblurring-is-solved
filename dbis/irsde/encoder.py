"""The encoder of the IR-SDE score network (ConditionalUNet): init conv, time embedding MLP and the four down stages.
The full network (net.py, IRSDE) subclasses it, so its modules keep the authors' names (init_conv, time_mlp, downs)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.attention import attn_block
from .blocks.embedding import SinusoidalPosEmb
from .blocks.resblock import ResBlock, default_conv


class IRSDEEncoder(nn.Module):
    """encode(xt, cond, t) -> (skips, bottleneck input, x_ (init conv output), t_emb) on the input reflect-padded to a
    multiple of 2**depth. forward(x, t=1) is the feature extractor of dbis.load_encoder: the score net's down path at
    the state xt = cond = x (the end of sampling), outputs [1/1 (nf), 1/2 (2 nf), 1/4 (4 nf), 1/8 (8 nf),
    1/8 (16 nf, after the last stage's conv)]."""

    def __init__(self, in_nc=3, nf=64, depth=4, **_):
        super().__init__()
        self.depth = depth
        time_dim = nf * 4
        self.init_conv = default_conv(in_nc * 2, nf, 7)
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(nf), nn.Linear(nf, time_dim), nn.GELU(),
                                      nn.Linear(time_dim, time_dim))
        self.downs = nn.ModuleList()
        info = []
        for i in range(depth):
            dim_in, dim_out = nf * 2 ** i, nf * 2 ** (i + 1)
            self.downs.append(nn.ModuleList([
                ResBlock(dim_in, dim_in, time_dim),
                ResBlock(dim_in, dim_in, time_dim),
                attn_block(dim_in),
                nn.Conv2d(dim_in, dim_out, 4, 2, 1) if i != depth - 1 else default_conv(dim_in, dim_out)]))
            info.append({"num_chs": dim_in, "reduction": 2 ** i, "module": f"downs.{i}"})
        info.append({"num_chs": nf * 2 ** depth, "reduction": 2 ** (depth - 1), "module": f"downs.{depth - 1}.3"})
        self.feature_info = info
        self.mult = 2 ** depth

    def _prep(self, xt, cond, time):
        if isinstance(time, (int, float)):
            time = torch.tensor([time]).to(xt.device)
        x = torch.cat([xt - cond, cond], dim=1)
        h, w = x.shape[2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), "reflect")
        return x, self.time_mlp(time)

    def encode(self, xt, cond, time):
        x, t = self._prep(xt, cond, time)
        x = self.init_conv(x)
        x_ = x.clone()
        skips = []
        for b1, b2, attn, down in self.downs:
            x = b1(x, t)
            skips.append(x)
            x = attn(b2(x, t))
            skips.append(x)
            x = down(x)
        return skips, x, x_, t

    def forward(self, x, t=1):
        skips, bott, _, _ = self.encode(x, x, t)
        return skips[1::2] + [bott]
