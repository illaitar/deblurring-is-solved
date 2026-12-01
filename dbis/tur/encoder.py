"""The encoder of TransWeather (Tenc of the authors: EncoderTransformer with the Tenc configuration). The full network
(net.py) subclasses TURTransWeatherEncoder, so the weights keep the authors' names (Tenc.*)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.transformer import Block, OverlapPatchEmbed, layer_norm

DIMS = (64, 128, 320, 512)


class Tenc(nn.Module):
    """Four stages (1/4, 1/8, 1/16, 1/32) plus the intra-patch branch (mini_patch_embed*, patch_block*) of TransWeather."""

    def __init__(self, heads=(1, 2, 4, 4), mlp=(2, 2, 2, 2), depths=(2, 2, 2, 2), sr=(4, 2, 2, 1)):
        super().__init__()
        d = DIMS
        self.patch_embed1 = OverlapPatchEmbed(7, 4, 3, d[0])
        self.patch_embed2 = OverlapPatchEmbed(3, 2, d[0], d[1])
        self.patch_embed3 = OverlapPatchEmbed(3, 2, d[1], d[2])
        self.patch_embed4 = OverlapPatchEmbed(3, 2, d[2], d[3])
        self.mini_patch_embed1 = OverlapPatchEmbed(3, 2, d[0], d[1])
        self.mini_patch_embed2 = OverlapPatchEmbed(3, 2, d[1], d[2])
        self.mini_patch_embed3 = OverlapPatchEmbed(3, 2, d[2], d[3])
        # mini_patch_embed4 of the authors is never used and absent from the checkpoint: left out
        for s in range(4):
            setattr(self, f"block{s + 1}", nn.ModuleList([Block(d[s], heads[s], mlp[s], sr[s]) for _ in range(depths[s])]))
            setattr(self, f"norm{s + 1}", layer_norm(d[s]))
        # the authors' patch blocks use heads[0], heads[1], heads[1] and sr[0], sr[1], sr[2]
        for s, (hd, mr, r) in enumerate(((heads[0], mlp[0], sr[0]), (heads[1], mlp[1], sr[1]), (heads[1], mlp[2], sr[2]))):
            setattr(self, f"patch_block{s + 1}", nn.ModuleList([Block(d[s + 1], hd, mr, r)]))
            setattr(self, f"pnorm{s + 1}", layer_norm(d[s + 1]))

    @staticmethod
    def _run(blocks, norm, x, h, w):
        for blk in blocks:
            x = blk(x, h, w)
        return norm(x).reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        outs = []
        x1, h1, w1 = self.patch_embed1(x)
        x2, h2, w2 = self.mini_patch_embed1(x1.permute(0, 2, 1).reshape(x.shape[0], DIMS[0], h1, w1))
        x1 = self._run(self.block1, self.norm1, x1, h1, w1)
        x2 = self._run(self.patch_block1, self.pnorm1, x2, h2, w2)
        outs.append(x1)
        for s in (2, 3, 4):
            pe = getattr(self, f"patch_embed{s}")
            x1, h1, w1 = pe(x1)
            x1 = x1.permute(0, 2, 1).reshape(x.shape[0], DIMS[s - 1], h1, w1) + x2
            if s < 4:
                x2, h2, w2 = getattr(self, f"mini_patch_embed{s}")(x1)
            x1 = self._run(getattr(self, f"block{s}"), getattr(self, f"norm{s}"),
                           x1.flatten(2).permute(0, 2, 1), h1, w1)
            outs.append(x1)
            if s < 4:
                x2 = self._run(getattr(self, f"patch_block{s}"), getattr(self, f"pnorm{s}"), x2, h2, w2)
        return outs


class TURTransWeatherEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> features at 1/4, 1/8, 1/16, 1/32 (64, 128, 320, 512 channels) of the frame
    replicate-padded to a multiple of 16, as the benchmark pads it."""
    mult = 16

    def __init__(self, **_):
        super().__init__()
        self.Tenc = Tenc()
        self.feature_info = [{"num_chs": c, "reduction": 4 * 2 ** i, "module": f"Tenc.norm{i + 1}"}
                             for i, c in enumerate(DIMS)]

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")

    def forward(self, x):
        return self.Tenc(self.pad(x))
