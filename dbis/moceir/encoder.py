"""The encoder of MoCE-IR: patch embedding, the three encoder stages with their downsampling and the latent group.
The full network (net.py, MoCEIR) subclasses it, so the weights keep the authors' names (patch_embed, enc, latent)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.transformer import Downsample, EncoderResidualGroup, OverlapPatchEmbed


class MoCEIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2, 1/4, 1/8 (latent, 8 dim)] for the input
    replicate-padded to a multiple of 16 (as the benchmark pads it)."""
    mult = 16

    def __init__(self, inp_channels=3, dim=48, levels=4, heads=(1, 2, 4, 8), num_blocks=(4, 6, 6, 8),
                 ffn_expansion_factor=2, LayerNorm_type="WithBias", mult=16, **_):
        super().__init__()
        self.mult = mult         # replicate padding multiple (UniMotionDeblur: 8, as its benchmark pads)
        dims = [dim * 2 ** i for i in range(levels)]
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim, bias=False)
        self.enc = nn.ModuleList([nn.ModuleList([
            EncoderResidualGroup(dims[i], heads[i], num_blocks[i], ffn_expansion_factor, LayerNorm_type, True),
            Downsample(dims[i])]) for i in range(levels - 1)])
        self.latent = EncoderResidualGroup(dims[-1], heads[-1], num_blocks[-1], ffn_expansion_factor, LayerNorm_type,
                                           True)
        self.feature_info = [{"num_chs": dims[i], "reduction": 2 ** i, "module": f"enc.{i}.0"} for i in range(levels - 1)]
        self.feature_info.append({"num_chs": dims[-1], "reduction": 2 ** (levels - 1), "module": "latent"})

    def pad(self, x):
        h, w = x.shape[-2:]
        if h % self.mult == 0 and w % self.mult == 0:
            return x
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")

    def encode(self, inp):
        feats = self.patch_embed(inp)
        skips = []
        for block, down in self.enc:
            feats = block(feats)
            skips.append(feats)
            feats = down(feats)
        return skips + [self.latent(feats)]

    def forward(self, x):
        return self.encode(self.pad(x))
