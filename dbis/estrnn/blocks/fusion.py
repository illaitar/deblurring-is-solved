"""GSA (global spatio-temporal attention: fusion of the 5 cell outputs) and Reconstructor of ESTRNN (model/ESTRNN.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rdb import act, conv1x1, conv5x5


class GSA(nn.Module):
    """hs: list of past + 1 + future cell outputs (n, 5c, h, w); the centre one (index past) is the reference."""

    def __init__(self, n_features=16, past_frames=2, future_frames=2, activation="gelu"):
        super().__init__()
        c = 5 * n_features
        self.center = past_frames
        related = past_frames + 1 + future_frames
        self.F_f = nn.Sequential(nn.Linear(2 * c, 4 * c), act(activation), nn.Linear(4 * c, 2 * c), nn.Sigmoid())
        self.F_p = nn.Sequential(conv1x1(2 * c, 4 * c), conv1x1(4 * c, 2 * c))
        self.condense = conv1x1(2 * c, c)
        self.fusion = conv1x1(related * c, related * c)

    def forward(self, hs):
        ref = hs[self.center]
        cors = []
        for i, h in enumerate(hs):
            if i != self.center:
                cor = torch.cat([ref, h], 1)
                w = self.F_f(F.adaptive_avg_pool2d(cor, (1, 1)).flatten(1))[..., None, None]
                cors.append(self.condense(w * self.F_p(cor)))
        cors.append(ref)
        return self.fusion(torch.cat(cors, 1))


class Reconstructor(nn.Module):
    """Two stride-2 transposed convs (1/4 -> 1) and a 5x5 conv to 3 channels."""

    def __init__(self, n_features=16, related_frames=5):
        super().__init__()
        c = n_features
        self.model = nn.Sequential(
            nn.ConvTranspose2d(5 * c * related_frames, 2 * c, 3, stride=2, padding=1, output_padding=1),
            nn.ConvTranspose2d(2 * c, c, 3, stride=2, padding=1, output_padding=1),
            conv5x5(c, 3))

    def forward(self, x):
        return self.model(x)
