"""The encoder of DATPRL-IR: patch embedding and the three Restormer encoder levels with their downsamplings (features
at 1, 1/2, 1/4 and 1/8). The full network (net.py) subclasses it, so its weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.restormer import Downsample, OverlapPatchEmbed, TransformerBlock


class DATPRLIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [enc1 (dim), enc2 (2 dim, 1/2), enc3 (4 dim, 1/4), latent input (8 dim, 1/8)]
    for the input zero-padded to a multiple of 8 (as the network pads)."""

    def __init__(self, dim=48, enc_blk_nums=(4, 6, 6), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, **_):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(3, dim)
        mk = lambda c, h, n: nn.Sequential(*[TransformerBlock(c, h, ffn_expansion_factor, bias) for _ in range(n)])
        self.encoder_level1 = mk(dim, heads[0], enc_blk_nums[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = mk(dim * 2, heads[1], enc_blk_nums[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = mk(dim * 4, heads[2], enc_blk_nums[2])
        self.down3_4 = Downsample(dim * 4)
        self.mult = 8
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "down3_4"}]

    def encode(self, x):
        out1 = self.encoder_level1(self.patch_embed(x))
        out2 = self.encoder_level2(self.down1_2(out1))
        out3 = self.encoder_level3(self.down2_3(out2))
        return [out1, out2, out3, self.down3_4(out3)]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult)))
