"""The encoder of BaryIR: patch embedding, three encoder levels and the source latent (level 4). The full network
(net.py, BaryIR) subclasses it, so its modules keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks import Downsample, LayerNorm, TransformerBlock


class BaryIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim), 1/2, 1/4, 1/8 (8 dim, the layer-normed source latent)] for the
    input replicate-padded to a multiple of 8, as the benchmark pads it."""
    mult = 8

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False,
                 LayerNorm_type="WithBias", **_):
        super().__init__()

        def tb(d, h, n):
            return nn.Sequential(*[TransformerBlock(d, h, ffn_expansion_factor, bias, LayerNorm_type) for _ in range(n)])

        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 3, 1, 1, bias=bias)     # OverlapPatchEmbed
        self.encoder_level1 = tb(dim, heads[0], num_blocks[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = tb(dim * 2, heads[1], num_blocks[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = tb(dim * 4, heads[2], num_blocks[2])
        self.down3_4 = Downsample(dim * 4)
        self.latent = tb(dim * 8, heads[3], num_blocks[3])
        self.LN = LayerNorm(dim * 8, LayerNorm_type)
        self.feature_info = [
            {"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
            {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
            {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
            {"num_chs": dim * 8, "reduction": 8, "module": "LN"},
        ]

    def encode(self, inp):
        """inp already padded to a multiple of 8."""
        e1 = self.encoder_level1(self.patch_embed.proj(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        src = self.LN(self.latent(self.down3_4(e3)))
        return [e1, e2, e3, src]

    @staticmethod
    def pad(x, mult=8):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % mult, 0, -h % mult), mode="replicate")

    def forward(self, x):
        return self.encode(self.pad(x))
