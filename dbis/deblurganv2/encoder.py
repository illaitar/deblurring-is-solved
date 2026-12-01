"""The encoder of DeblurGAN-v2: the backbone (Inception-ResNet-v2 or MobileNetV2) and the FPN top-down path. The full
network (net.py) subclasses it, so the weights keep the authors' names (fpn.enc0..4, fpn.lateral0..4, fpn.td1..3)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.fpn_head import conv_norm_relu
from .blocks.inception import BasicConv2d, Block17, Block35, Mixed_5b, Mixed_6a, Mixed_7a
from .blocks.mobilenet import mobilenet_features


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


class FPN(nn.Module):
    def __init__(self, backbone="inception", bn_batch_stats=True):
        super().__init__()
        bs = bn_batch_stats
        self.backbone = backbone
        if backbone == "inception":
            nf, chs = 256, (32, 64, 192, 1088, 2080)
            B = lambda *a, **k: BasicConv2d(*a, batch_stats=bs, **k)  # noqa: E731
            self.enc0 = B(3, 32, 3, 2)
            self.enc1 = nn.Sequential(B(32, 32, 3, 1), B(32, 64, 3, 1, 1), nn.MaxPool2d(3, stride=2))
            self.enc2 = nn.Sequential(B(64, 80, 1, 1), B(80, 192, 3, 1), nn.MaxPool2d(3, stride=2))
            self.enc3 = nn.Sequential(Mixed_5b(bs), nn.Sequential(*[Block35(0.17, bs) for _ in range(10)]), Mixed_6a(bs))
            self.enc4 = nn.Sequential(nn.Sequential(*[Block17(0.10, bs) for _ in range(20)]), Mixed_7a(bs))
        else:
            nf, chs = 128, (16, 24, 32, 64, 160)
            f = mobilenet_features(bs)
            self.enc0, self.enc1, self.enc2 = nn.Sequential(*f[0:2]), nn.Sequential(*f[2:4]), nn.Sequential(*f[4:7])
            self.enc3, self.enc4 = nn.Sequential(*f[7:11]), nn.Sequential(*f[11:16])
        self.td1, self.td2, self.td3 = conv_norm_relu(nf, nf), conv_norm_relu(nf, nf), conv_norm_relu(nf, nf)
        self.lateral4 = nn.Conv2d(chs[4], nf, 1, bias=False)
        self.lateral3 = nn.Conv2d(chs[3], nf, 1, bias=False)
        self.lateral2 = nn.Conv2d(chs[2], nf, 1, bias=False)
        self.lateral1 = nn.Conv2d(chs[1], nf, 1, bias=False)
        self.lateral0 = nn.Conv2d(chs[0], nf // 2, 1, bias=False)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        if self.backbone == "inception":     # unpadded convs: the authors re-align the maps with reflect pads
            p = lambda t, s: F.pad(t, s, "reflect")  # noqa: E731
            l4, l3, l2 = p(self.lateral4(e4), (1,) * 4), p(self.lateral3(e3), (1,) * 4), self.lateral2(e2)
            l1, l0 = p(self.lateral1(e1), (1,) * 4), self.lateral0(e0)
            m3 = self.td1(l3 + up2(l4))
            m2 = self.td2(p(l2, (1, 2, 1, 2)) + up2(m3))
            m1 = self.td3(l1 + up2(m2))
            return p(l0, (0, 1, 0, 1)), m1, m2, m3, l4
        l4 = self.lateral4(e4)
        m3 = self.td1(self.lateral3(e3) + up2(l4))
        m2 = self.td2(self.lateral2(e2) + up2(m3))
        m1 = self.td3(self.lateral1(e1) + up2(m2))
        return self.lateral0(e0), m1, m2, m3, l4


class DeblurGANv2Encoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> the five FPN maps (1/2, 1/4, 1/8, 1/16, 1/32) for the input replicate-padded
    to a multiple of 32 and mapped to [-1, 1], as the network does it."""
    mult = 32

    def __init__(self, backbone="inception", bn_batch_stats=True, **_):
        super().__init__()
        self.fpn = FPN(backbone, bn_batch_stats)
        nf = 256 if backbone == "inception" else 128
        self.feature_info = [{"num_chs": c, "reduction": r, "module": f"fpn.{m}"} for c, r, m in
                             ((nf // 2, 2, "lateral0"), (nf, 4, "td3"), (nf, 8, "td2"), (nf, 16, "td1"),
                              (nf, 32, "lateral4"))]

    def _prep(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") * 2.0 - 1.0

    def forward(self, x):
        return list(self.fpn(self._prep(x)))
