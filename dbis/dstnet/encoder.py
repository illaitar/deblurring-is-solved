"""The per-frame encoder of DSTNet: the first conv, two Haar splits and the two high-frequency branches, before the
temporal blocks and the propagation. The full network (net.py, DSTNet) subclasses it, so its modules keep their names
(feat_extractor, x_wave_1_conv1/2, x_wave_2_conv1/2) in the weights."""
import torch.nn as nn

from ..dstnetplus.blocks.haar import Haar


class DSTNetEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 16) -> [full size (n, c, h, w), processed high bands at
    1/2 (n, 3 c, h/2, w/2), low band at 1/4 (n, c, h/4, w/4), processed high bands at 1/4 (n, 3 c, h/4, w/4)]."""

    def __init__(self, num_feat=64, **_):
        super().__init__()
        self.feat_extractor = nn.Conv3d(3, num_feat, (1, 3, 3), 1, (0, 1, 1), bias=True)
        self.wave = Haar(num_feat)
        self.x_wave_1_conv1 = nn.Conv2d(num_feat * 3, num_feat * 3, 1, 1, 0, groups=3)
        self.x_wave_1_conv2 = nn.Conv2d(num_feat * 3, num_feat * 3, 1, 1, 0, groups=3)
        self.x_wave_2_conv1 = nn.Conv2d(num_feat * 3, num_feat * 3, 1, 1, 0, groups=3)
        self.x_wave_2_conv2 = nn.Conv2d(num_feat * 3, num_feat * 3, 1, 1, 0, groups=3)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.feature_info = [{"num_chs": num_feat, "reduction": 1, "module": "feat_extractor"},
                             {"num_chs": 3 * num_feat, "reduction": 2, "module": "x_wave_1_conv2 (high bands)"},
                             {"num_chs": num_feat, "reduction": 4, "module": "wave (low band)"},
                             {"num_chs": 3 * num_feat, "reduction": 4, "module": "x_wave_2_conv2 (high bands)"}]

    def encode_clip(self, lrs):
        """lrs (b, t, 3, h, w) -> the four features of forward, frames flattened to (b t)."""
        b, t, c, h, w = lrs.shape
        f = self.feat_extractor(lrs.permute(0, 2, 1, 3, 4))                 # b c t h w (Conv3d as the authors)
        f = f.permute(0, 2, 1, 3, 4).reshape(b * t, -1, h, w)
        l1, h1 = self.wave(f)
        h1 = self.x_wave_1_conv2(self.lrelu(self.x_wave_1_conv1(h1)))
        l2, h2 = self.wave(l1)
        h2 = self.x_wave_2_conv2(self.lrelu(self.x_wave_2_conv1(h2)))
        return [f, h1, l2, h2]

    def forward(self, x):
        return self.encode_clip(x.unsqueeze(1))
