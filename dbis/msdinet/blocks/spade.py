"""Degradation injection of MSDI-Net (basicsr/models/archs/architecture1.py SPADEResnetBlock1 and normalization1.py
SPADE1; derived from NVIDIA SPADE, CC BY-NC-SA 4.0). Spectral norm is folded into conv_0 (dbis/msdinet/net.py fold).
SPADE1 does not normalise its input (the authors' param_free_norm is constructed but unused; its buffers are dropped)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SPADE1(nn.Module):
    def __init__(self, norm_nc, label_nc, ks=3, nhidden=128, relu_slope=0.2):
        super().__init__()
        pw = ks // 2
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc + norm_nc, label_nc, 1, 1, 0), nn.LeakyReLU(relu_slope, inplace=False),
            nn.Conv2d(label_nc, nhidden, ks, padding=pw), nn.LeakyReLU(relu_slope, inplace=False),
            nn.Conv2d(nhidden, nhidden, ks, padding=pw), nn.LeakyReLU(relu_slope, inplace=False))
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, ks, padding=pw)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, ks, padding=pw)

    def forward(self, x, segmap):
        segmap = F.interpolate(segmap, size=x.size()[2:], mode="nearest")
        actv = self.mlp_shared(torch.cat((x, segmap), dim=1))
        return x * (1 + self.mlp_gamma(actv)) + self.mlp_beta(actv)


class SPADEResnetBlock1(nn.Module):
    """x + conv_0(leaky_relu(SPADE1(x, latent))); fin == fout in MSDI-Net, so no learned shortcut."""

    def __init__(self, fin, fout, label_nc):
        super().__init__()
        assert fin == fout
        self.conv_0 = nn.Conv2d(fin, min(fin, fout), 3, padding=1)
        self.norm_0 = SPADE1(fin, label_nc)

    def forward(self, x, seg):
        return x + self.conv_0(F.leaky_relu(self.norm_0(x, seg), 2e-1))
