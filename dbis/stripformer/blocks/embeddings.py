"""The convolutional parts of Stripformer: Embeddings (residual stages at 1/1 and 1/2, stride-2 convs down to 1/4 with
320 channels) and Embeddings_output (the decoder: transposed convs, six strip blocks at 1/2 with 192 channels, the
output conv)."""
import torch
import torch.nn as nn

from .inter_sa import Inter_SA
from .intra_sa import Intra_SA


def _act():
    return nn.LeakyReLU(0.2, True)


def _res(c):
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1), _act(), nn.Conv2d(c, c, 3, padding=1))


class Embeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = _act()
        self.en_layer1_1 = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), _act())
        self.en_layer1_2, self.en_layer1_3, self.en_layer1_4 = _res(64), _res(64), _res(64)
        self.en_layer2_1 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1), _act())
        self.en_layer2_2, self.en_layer2_3, self.en_layer2_4 = _res(128), _res(128), _res(128)
        self.en_layer3_1 = nn.Sequential(nn.Conv2d(128, 320, 3, stride=2, padding=1), _act())

    def forward(self, x):
        a = self.activation
        hx = self.en_layer1_1(x)
        for m in (self.en_layer1_2, self.en_layer1_3, self.en_layer1_4):
            hx = a(m(hx) + hx)
        r1 = hx
        hx = self.en_layer2_1(hx)
        for m in (self.en_layer2_2, self.en_layer2_3, self.en_layer2_4):
            hx = a(m(hx) + hx)
        return self.en_layer3_1(hx), r1, hx


class Embeddings_output(nn.Module):  # noqa: N801
    def __init__(self):
        super().__init__()
        self.activation = _act()
        dim, heads = 192, 3
        self.de_layer3_1 = nn.Sequential(nn.ConvTranspose2d(320, 192, 4, stride=2, padding=1), _act())
        self.de_layer2_2 = nn.Sequential(nn.Conv2d(192 + 128, 192, 1), _act())
        for i in range(1, 7):
            setattr(self, f"de_block_{i}", (Intra_SA if i % 2 else Inter_SA)(dim, heads))
        self.de_layer2_1 = nn.Sequential(nn.ConvTranspose2d(192, 64, 4, stride=2, padding=1), _act())
        self.de_layer1_3 = nn.Sequential(nn.Conv2d(128, 64, 1), _act(), nn.Conv2d(64, 64, 3, padding=1))
        self.de_layer1_2 = _res(64)
        self.de_layer1_1 = nn.Sequential(nn.Conv2d(64, 3, 3, padding=1), _act())

    def forward(self, x, r1, r2):
        a = self.activation
        hx = self.de_layer2_2(torch.cat((self.de_layer3_1(x), r2), dim=1))
        for i in range(1, 7):
            hx = getattr(self, f"de_block_{i}")(hx)
        hx = self.de_layer2_1(hx)
        hx = a(self.de_layer1_3(torch.cat((hx, r1), dim=1)) + hx)
        hx = a(self.de_layer1_2(hx) + hx)
        return self.de_layer1_1(hx)
