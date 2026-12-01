"""The first part of RVRT: SpyNet and the shallow feature extraction (two stride-2 Conv3d and an RSTBWithInputConv,
features at 1/4 of the frame size). The full network (net.py) subclasses it, so the weights keep the authors' names
(spynet., feat_extract.)."""
import torch.nn as nn

from .blocks.common import ND_C, Permute
from .blocks.spynet import SpyNet
from .blocks.swin import RSTBWithInputConv


class RVRTEncoder(nn.Module):
    """forward(lqs (n, t, 3, h, w) in [0, 1], t a multiple of clip_size) -> [(n, t, embed_dims[0], h/4, w/4)]."""

    def __init__(self, clip_size=2, img_size=(2, 64, 64), window_size=(2, 8, 8), num_blocks=(1, 2, 1),
                 depths=(2, 2, 2), embed_dims=(192, 192, 192), num_heads=(6, 6, 6), mlp_ratio=2., qkv_bias=True,
                 qk_scale=None, inputconv_groups=(1, 3, 3, 3, 3, 3), nonblind_denoising=False, **_):
        super().__init__()
        self.spynet = SpyNet()
        self.feat_extract = nn.Sequential(
            Permute(*ND_C),
            nn.Conv3d(4 if nonblind_denoising else 3, embed_dims[0], (1, 3, 3), (1, 2, 2), (0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv3d(embed_dims[0], embed_dims[0], (1, 3, 3), (1, 2, 2), (0, 1, 1)),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            Permute(*ND_C),
            RSTBWithInputConv(in_channels=embed_dims[0], kernel_size=(1, 3, 3), groups=inputconv_groups[0],
                              num_blocks=num_blocks[0], dim=embed_dims[0], input_resolution=[1, img_size[1], img_size[2]],
                              depth=depths[0], num_heads=num_heads[0], window_size=[1, window_size[1], window_size[2]],
                              mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, norm_layer=nn.LayerNorm))
        self.feature_info = [{"num_chs": embed_dims[0], "reduction": 4, "module": "feat_extract"}]

    def forward(self, lqs):
        return [self.feat_extract(lqs)]
