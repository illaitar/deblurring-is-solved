"""The prior branch of DiffIR-S2 (S2_arch.py CPEN, denoise; ldm/ddpm.py DDPM eval path): CPEN encodes the blurry
frame into a condition c, and 4 DDPM mean steps (x0 parameterization, no clipping, no added noise) from a Gaussian
vector give the image prior representation IPR (256 values) that modulates every DIRformer block."""
import math

import torch
import torch.nn as nn


class ResBlock(nn.Module):                      # DiffIR/archs/common.py ResBlock (conv, LeakyReLU 0.1, conv, + x)
    def __init__(self, n_feats, kernel_size=3):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2),
                                  nn.LeakyReLU(0.1, True),
                                  nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2))

    def forward(self, x):
        return self.body(x) + x


class CPEN(nn.Module):
    def __init__(self, n_feats=64, n_encoder_res=6):
        super().__init__()
        E = [nn.Conv2d(48, n_feats, 3, padding=1), nn.LeakyReLU(0.1, True)]
        E += [ResBlock(n_feats) for _ in range(n_encoder_res)]
        E += [nn.Conv2d(n_feats, n_feats * 2, 3, padding=1), nn.LeakyReLU(0.1, True),
              nn.Conv2d(n_feats * 2, n_feats * 2, 3, padding=1), nn.LeakyReLU(0.1, True),
              nn.Conv2d(n_feats * 2, n_feats * 4, 3, padding=1), nn.LeakyReLU(0.1, True),
              nn.AdaptiveAvgPool2d(1)]
        self.E = nn.Sequential(*E)
        self.mlp = nn.Sequential(nn.Linear(n_feats * 4, n_feats * 4), nn.LeakyReLU(0.1, True),
                                 nn.Linear(n_feats * 4, n_feats * 4), nn.LeakyReLU(0.1, True))
        self.pixel_unshuffle = nn.PixelUnshuffle(4)

    def forward(self, x):
        return self.mlp(self.E(self.pixel_unshuffle(x)).flatten(1))


class ResMLP(nn.Module):
    def __init__(self, n_feats=512):
        super().__init__()
        self.resmlp = nn.Sequential(nn.Linear(n_feats, n_feats), nn.LeakyReLU(0.1, True))

    def forward(self, x):
        return self.resmlp(x)


class denoise(nn.Module):
    def __init__(self, n_feats=64, n_denoise_res=5, timesteps=5):
        super().__init__()
        self.max_period = timesteps * 10
        n4 = 4 * n_feats
        layers = [nn.Linear(n4 * 2 + 1, n4), nn.LeakyReLU(0.1, True)] + [ResMLP(n4) for _ in range(n_denoise_res)]
        self.resmlp = nn.Sequential(*layers)

    def forward(self, x, t, c):
        t = (t.float() / self.max_period).view(-1, 1)
        return self.resmlp(torch.cat([c, t, x], dim=1))


def posterior_coefs(timesteps, linear_start, linear_end):
    """posterior_mean_coef1, coef2 of ldm/ddpm.py (linear schedule, float64, stored as float32) as Python floats."""
    betas = (torch.linspace(linear_start ** 0.5, linear_end ** 0.5, timesteps, dtype=torch.float64, device="cpu") ** 2
             ).tolist()
    ac, p = [], 1.0
    for b in betas:
        p *= 1.0 - b
        ac.append(p)
    prev = [1.0] + ac[:-1]
    c1 = [b * math.sqrt(q) / (1.0 - a) for b, q, a in zip(betas, prev, ac)]
    c2 = [(1.0 - q) * math.sqrt(1.0 - b) / (1.0 - a) for b, q, a in zip(betas, prev, ac)]
    f32 = lambda v: torch.tensor(v, dtype=torch.float32, device="cpu").tolist()   # noqa: E731
    return f32(c1), f32(c2)
