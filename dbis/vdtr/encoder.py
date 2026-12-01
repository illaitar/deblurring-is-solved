"""The per-frame encoder of VDTR: patch embedding (4x4 space-to-depth + 1x1 conv) and the transformer U-Net, before the
temporal fusion. The full network (net.py) subclasses it, so its weights keep the authors' names (img2feats.*,
feature_encoder.*)."""
import torch.nn as nn

from .blocks.local_transformer import Downsample
from .blocks.trans_unet import TransUnet


class VDTREncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 16) -> [features (n, inner_channels, h/4, w/4)]."""

    def __init__(self, in_channels=3, inner_channels=256, patch_embedding_size=4, num_heads=8, dropout=0.0,
                 ms_fuse=True, **_):
        super().__init__()
        self.down_times = patch_embedding_size
        self.img2feats = Downsample(in_channels, inner_channels, patch_embedding_size)
        self.feature_encoder = TransUnet(inner_channels, patch_size=4, num_encoder_layers=(1, 1, 1),
                                         num_decoder_layers=(1, 1), num_heads=num_heads, dropout=dropout,
                                         ms_fuse=ms_fuse)
        self.feature_info = [{"num_chs": inner_channels, "reduction": patch_embedding_size,
                              "module": "feature_encoder"}]

    def encode(self, x):
        return self.feature_encoder(self.img2feats(x))

    def forward(self, x):
        return [self.encode(x)]
