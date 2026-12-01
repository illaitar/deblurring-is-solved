"""The encoder of DeblurDiNAT-L: the convolutional Embeddings (three levels of residual conv pairs) and the two
multi-scale fusion LGFFs. The full network (net.py) subclasses it, so the weights keep the authors' names
(encoder.*, multi_scale_fusion_level1/2.*)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import LGFF


def _pair(c):
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(0.2, True), nn.Conv2d(c, c, 3, padding=1))


class Embeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.activation = nn.LeakyReLU(0.2, True)
        self.en_layer1_1 = nn.Sequential(nn.Conv2d(3, dim, 3, padding=1), nn.LeakyReLU(0.2, True))
        self.en_layer1_2, self.en_layer1_3, self.en_layer1_4 = _pair(dim), _pair(dim), _pair(dim)
        self.en_layer2_1 = nn.Sequential(nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1), nn.LeakyReLU(0.2, True))
        self.en_layer2_2, self.en_layer2_3, self.en_layer2_4 = _pair(dim * 2), _pair(dim * 2), _pair(dim * 2)
        self.en_layer3_1 = nn.Sequential(nn.Conv2d(dim * 2, dim * 4, 3, stride=2, padding=1), nn.LeakyReLU(0.2, True))
        self.en_layer3_2, self.en_layer3_3, self.en_layer3_4 = _pair(dim * 4), _pair(dim * 4), _pair(dim * 4)

    def forward(self, x):
        a = self.activation
        hx = self.en_layer1_1(x)
        for m in (self.en_layer1_2, self.en_layer1_3, self.en_layer1_4):
            hx = a(m(hx) + hx)
        r1 = hx
        hx = self.en_layer2_1(hx)
        for m in (self.en_layer2_2, self.en_layer2_3, self.en_layer2_4):
            hx = a(m(hx) + hx)
        r2 = hx
        hx = self.en_layer3_1(hx)
        for m in (self.en_layer3_2, self.en_layer3_3, self.en_layer3_4):
            hx = a(m(hx) + hx)
        return hx, r1, r2


class DeblurDiNATEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [fused 1/1 (dim), fused 1/2 (2 dim), 1/4 (4 dim)].
    H, W must be multiples of 4 (the full network replicate-pads to that)."""

    def __init__(self, dim=64, ffn_expansion_factor=1, bias=False, **_):
        super().__init__()
        self.encoder = Embeddings(dim)
        self.multi_scale_fusion_level1 = LGFF(dim * 7, dim, ffn_expansion_factor, bias)
        self.multi_scale_fusion_level2 = LGFF(dim * 7, dim * 2, ffn_expansion_factor, bias)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "multi_scale_fusion_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "multi_scale_fusion_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder"}]
        self.mult = 4

    def encode(self, x):
        """x: centred input (x - 0.5), H, W multiples of 4."""
        hx, r1, r2 = self.encoder(x)
        hx2 = F.interpolate(hx, scale_factor=2)
        hx1 = F.interpolate(hx2, scale_factor=2)
        f1 = self.multi_scale_fusion_level1(torch.cat((r1, F.interpolate(r2, scale_factor=2), hx1), 1))
        f2 = self.multi_scale_fusion_level2(torch.cat((F.interpolate(r1, scale_factor=0.5), r2, hx2), 1))
        return [f1, f2, hx]

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return self.encode(x - 0.5)
