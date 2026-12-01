"""The encoder of FFTformer: patch embedding and the three encoder levels (1/1, 1/2, 1/4). The full network (net.py)
subclasses it, so the weights keep the authors' names (patch_embed, encoder_level1..3, down1_2, down2_3)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.block import Downsample, OverlapPatchEmbed, TransformerBlock


class FFTformerEncoder(nn.Module):
    """forward(x [B, 3, H, W]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim)] for the input replicate-padded to a
    multiple of 32, as the network pads it."""
    mult = 32

    def __init__(self, dim=48, num_blocks=(6, 6, 12, 8), ffn_expansion_factor=3, bias=False, **_):
        super().__init__()
        e = ffn_expansion_factor
        self.patch_embed = OverlapPatchEmbed(3, dim)
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim, e, bias) for _ in range(num_blocks[0])])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim * 2, e, bias) for _ in range(num_blocks[1])])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim * 4, e, bias) for _ in range(num_blocks[2])])
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"}]

    def encode(self, x):
        e1 = self.encoder_level1(self.patch_embed(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
