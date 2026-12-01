"""SFconv of ChaIR (models/layers.py): four chained 3x3 conv + GELU branches, mixed by a softmax attention over the
branches computed from their global average; out = mix * gamma + x."""
import torch
import torch.nn as nn


def _conv_gelu(c):
    return nn.Sequential(nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1), nn.GELU())


class SFconv(nn.Module):
    def __init__(self, features, M=4, r=2, L=32):
        super().__init__()
        d = max(int(features / r), L)
        self.features = features
        self.convs = nn.ModuleList([])
        self.convh = _conv_gelu(features)
        self.convm = _conv_gelu(features)
        self.convl = _conv_gelu(features)
        self.convll = _conv_gelu(features)
        self.fc = nn.Conv2d(features, d, 1, 1, 0)
        self.fcs = nn.ModuleList([nn.Conv2d(d, features, 1, 1, 0) for _ in range(M)])
        self.softmax = nn.Softmax(dim=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.out = nn.Conv2d(features, features, 1, 1, 0)
        self.gamma = nn.Parameter(torch.zeros((1, features, 1, 1)))

    def forward(self, x):
        lowlow = self.convll(x)
        low = self.convl(lowlow)
        middle = self.convm(low)
        high = self.convh(middle)
        fea_z = self.fc(self.gap(low + middle + high + lowlow))
        att = self.softmax(torch.cat([f(fea_z) for f in self.fcs], dim=1))
        high_att, middle_att, low_att, lowlow_att = torch.chunk(att, 4, dim=1)
        out = self.out(high * high_att + middle * middle_att + low * low_att + lowlow * lowlow_att)
        return out * self.gamma + x
