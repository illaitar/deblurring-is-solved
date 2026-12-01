"""The encoder of DFPIR: patch embedding, three Restormer encoder levels with their downsamplings, and the latent
blocks at 1/8. The full network (net.py) subclasses it, so the authors' weight names are kept."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.restormer import Downsample, OverlapPatchEmbed, TransformerBlock


class DFPIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, latent blocks, before
    the text-guided perturbation)], for the input replicate-padded to a multiple of 16 as the network pads it."""

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, **_):
        super().__init__()
        e = ffn_expansion_factor
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim, heads[0], e) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1], e) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim * 4, heads[2], e) for _ in range(num_blocks[2])])
        self.down3_4 = Downsample(dim * 4)
        self.latent = nn.Sequential(*[TransformerBlock(dim * 8, heads[3], e) for _ in range(num_blocks[3])])
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]
        self.mult = 16

    def encode(self, x):
        e1 = self.encoder_level1(self.patch_embed(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
