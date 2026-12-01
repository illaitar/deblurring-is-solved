"""The temporal fusion of VRNN (VRNN.py fusion_new): each neighbour's features, concatenated with the centre frame's,
are weighted by channel attention and spatial attention (CBAM style) and reduced by a 1x1 conv; a 1x1 conv mixes all."""
import torch
import torch.nn as nn

from .rdb import conv1x1


class ChannelAttention(nn.Module):
    def __init__(self, in_planes):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // 5, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 5, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        a = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        m = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(a + m)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.cat([torch.mean(x, dim=1, keepdim=True), torch.max(x, dim=1, keepdim=True)[0]], dim=1)
        return self.sigmoid(self.conv1(x))


class Fusion(nn.Module):
    """fusion_new of the authors: fm = 2 ff + 1 feature maps (5 n_feats channels each), the centre at index ff."""

    def __init__(self, ff=2, fb=2, n_feats=16):
        super().__init__()
        c = 5 * n_feats
        self.time_attention = ChannelAttention(2 * c)
        self.space_attention = SpatialAttention()
        self.center = ff
        self.conv1 = conv1x1(2 * c, c)
        self.conv2 = conv1x1(c * (ff * 2 + 1), c * (ff * 2 + 1))

    def forward(self, fm):
        ref = fm[self.center]
        out = []
        for i, f in enumerate(fm):
            if i != self.center:
                m = torch.cat([ref, f], dim=1)
                m = self.time_attention(m) * m
                m = self.space_attention(m) * m
                out.append(self.conv1(m))
        out.append(ref)
        return self.conv2(torch.cat(out, dim=1))
