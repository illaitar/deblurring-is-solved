"""The encoder of VLU-Net: the CLIP degradation extractor, the two patch embeddings (feature and image branch), the
three encoder unfolding stages and the latent stage. The full network (net.py, VLUNet) subclasses it, so its modules
keep the authors' names in the weights (model_degradation.*, patch_embed, encoder_level1, down1_2, ...)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.clip import DegradationExtractor
from .blocks.restormer import Downsample, OverlapPatchEmbed
from .blocks.unfolding import DUN_BaseBlock


class VLUNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2, 1/4, 1/8 (8 dim, the latent)], for the input
    replicate-padded to a multiple of 16 as the benchmark pads it."""
    mult = 16

    def __init__(self, de_dim=7, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66, **_):
        super().__init__()
        e = ffn_expansion_factor
        self.model_degradation = DegradationExtractor()
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.patch_embed_i = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = DUN_BaseBlock(de_dim, 1, num_blocks[0], dim, heads[0], e)
        self.down1_2 = Downsample(dim)
        self.down1_2_i = Downsample(dim)       # in the checkpoint, unused: the authors' forward uses down1_2 for both
        self.encoder_level2 = DUN_BaseBlock(de_dim, 2, num_blocks[1], dim * 2, heads[1], e)
        self.down2_3 = Downsample(dim * 2)
        self.down2_3_i = Downsample(dim * 2)
        self.encoder_level3 = DUN_BaseBlock(de_dim, 3, num_blocks[2], dim * 4, heads[2], e)
        self.down3_4 = Downsample(dim * 4)
        self.down3_4_i = Downsample(dim * 4)
        self.latent = DUN_BaseBlock(de_dim, 4, num_blocks[3], dim * 8, heads[3], e)
        self.feature_info = [{"num_chs": dim * 2 ** s, "reduction": 2 ** s,
                              "module": ["encoder_level1", "encoder_level2", "encoder_level3", "latent"][s]}
                             for s in range(4)]

    def encode(self, inp):
        """inp padded to a multiple of 16 -> (features, image-branch features, degradation vector)."""
        deg = self.model_degradation(inp)
        o1, i1 = self.encoder_level1(self.patch_embed(inp), self.patch_embed_i(inp), deg)
        o2, i2 = self.encoder_level2(self.down1_2(o1), self.down1_2(i1), deg)
        o3, i3 = self.encoder_level3(self.down2_3(o2), self.down2_3_i(i2), deg)
        lat, il = self.latent(self.down3_4(o3), self.down3_4_i(i3), deg)
        return [o1, o2, o3, lat], [i1, i2, i3, il], deg

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))[0]
