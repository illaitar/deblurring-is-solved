"""Blocks of MobileNetV2 as in the authors' models/mobilenet_v2.py (stem conv_bn and InvertedResidual)."""
import torch.nn as nn

from .norm import BatchNorm


def conv_bn(cin, cout, stride, bs=True):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), BatchNorm(cout, batch_stats=bs),
                         nn.ReLU6())


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride, expand_ratio, bs=True):
        super().__init__()
        hid = round(cin * expand_ratio)
        self.use_res_connect = stride == 1 and cin == cout
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(cin, hid, 1, 1, 0, bias=False), BatchNorm(hid, batch_stats=bs), nn.ReLU6()]
        layers += [nn.Conv2d(hid, hid, 3, stride, 1, groups=hid, bias=False), BatchNorm(hid, batch_stats=bs), nn.ReLU6(),
                   nn.Conv2d(hid, cout, 1, 1, 0, bias=False), BatchNorm(cout, batch_stats=bs)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


def mobilenet_features(bs=True):
    """features[0:16] of MobileNetV2 (width 1): the stem and the first 15 inverted residuals."""
    f, c = [conv_bn(3, 32, 2, bs)], 32
    for t, o, n, s in [[1, 16, 1, 1], [6, 24, 2, 2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2]]:
        for i in range(n):
            f.append(InvertedResidual(c, o, s if i == 0 else 1, t, bs))
            c = o
    return f
