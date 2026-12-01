"""The encoder of X-Restormer: the patch embedding, the three encoder levels and the latent level (features at 1, 1/2,
1/4 and 1/8). The full network (net.py) subclasses it, so its modules keep the authors' names in the weights."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.transformer import TransformerBlock


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 3, 1, 1, bias=False), nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


def stage(n, dim, window_size, overlap, ch_heads, sp_heads, dim_head, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, window_size, overlap, ch_heads, sp_heads, dim_head, ffn, bias, ln)
                           for _ in range(n)])


class XRestormerEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [48 ch at 1, 96 at 1/2, 192 at 1/4, 384 at 1/8 (latent)], for the input
    padded to a multiple of 64 (replicate, as the benchmark; pad_mode="reflect" is the authors' pre_process).
    Defaults: options/test/003_xrestormer_deblur.yml."""

    def __init__(self, inp_channels=3, dim=48, num_blocks=(2, 4, 4, 4), channel_heads=(1, 2, 4, 8),
                 spatial_heads=(1, 2, 4, 8), overlap_ratio=(0.5, 0.5, 0.5, 0.5), window_size=8, spatial_dim_head=16,
                 bias=False, ffn_expansion_factor=2.66, LayerNorm_type="WithBias", pad=64, pad_mode="replicate", **_):
        super().__init__()
        def st(lvl, n, ch=None):
            return stage(n, ch or dim * 2 ** lvl, window_size, overlap_ratio[lvl], channel_heads[lvl],
                         spatial_heads[lvl], spatial_dim_head, ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = st(0, num_blocks[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = st(1, num_blocks[1])
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = st(2, num_blocks[2])
        self.down3_4 = Downsample(dim * 4)
        self.latent = st(3, num_blocks[3])
        self.pad, self.pad_mode = pad, pad_mode
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def check_image_size(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.pad, -w % self.pad
        return F.pad(x, (0, pw, 0, ph), mode=self.pad_mode) if (ph or pw) else x

    def encode(self, x):
        e1 = self.encoder_level1(self.patch_embed(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        return self.encode(self.check_image_size(x))
