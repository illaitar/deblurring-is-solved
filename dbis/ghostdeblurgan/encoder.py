"""The encoder of Ghost-DeblurGAN: the GhostNet backbone and the FPN top-down path (module fpn, with the authors' names
fpn.features.*, fpn.td1-3, fpn.lateral0-4). The full network (net.py) subclasses it."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.fpn_parts import ghost_norm_relu
from .blocks.ghostnet import GhostNetFeatures


class FPN(nn.Module):
    def __init__(self, num_filters=128):
        super().__init__()
        self.features = GhostNetFeatures()
        self.td1 = ghost_norm_relu(num_filters, num_filters)
        self.td2 = ghost_norm_relu(num_filters, num_filters)
        self.td3 = ghost_norm_relu(num_filters, num_filters)
        self.lateral4 = nn.Conv2d(160, num_filters, 1, bias=False)
        self.lateral3 = nn.Conv2d(80, num_filters, 1, bias=False)
        self.lateral2 = nn.Conv2d(40, num_filters, 1, bias=False)
        self.lateral1 = nn.Conv2d(24, num_filters, 1, bias=False)
        self.lateral0 = nn.Conv2d(16, num_filters // 2, 1, bias=False)

    def forward(self, x):
        f = self.features
        enc0 = f.act1(f.bn1(f.conv_stem(x)))
        enc1 = f.blocks_1(f.blocks_0(enc0))
        enc2 = f.blocks_3(f.blocks_2(enc1))
        enc3 = f.blocks_5(f.blocks_4(enc2))
        enc4 = f.blocks_7(f.blocks_6(enc3))
        lateral4 = self.lateral4(enc4)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="nearest")  # noqa: E731
        map3 = self.td1(self.lateral3(enc3) + up(lateral4))
        map2 = self.td2(self.lateral2(enc2) + up(map3))
        map1 = self.td3(self.lateral1(enc1) + up(map2))
        return self.lateral0(enc0), map1, map2, map3, lateral4


class GhostDeblurGANEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [-1, 1], H, W multiples of 32) -> [map0 (64 ch, 1/2), map1 (128, 1/4), map2 (1/8),
    map3 (1/16), map4 (1/32)]."""

    def __init__(self, num_filters_fpn=128, **_):
        super().__init__()
        self.fpn = FPN(num_filters_fpn)
        self.feature_info = [{"num_chs": num_filters_fpn // 2, "reduction": 2, "module": "fpn.lateral0"}] + [
            {"num_chs": num_filters_fpn, "reduction": r, "module": m}
            for r, m in ((4, "fpn.td3"), (8, "fpn.td2"), (16, "fpn.td1"), (32, "fpn.lateral4"))]

    def forward(self, x):
        return list(self.fpn(x))
