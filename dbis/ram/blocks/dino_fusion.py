"""The DINOv2-to-Restormer parts of RestormerRFR (ram/archs/restormerRFR_arch.py): the gate that mixes two DINOv2
layers (DinoFeatureFusion), the conv adapter to the restoration width (DRAdaptation) and the 1x1 fusion with a
residual (DinoRestoreFeatureFusion). Names as the authors'."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemperatureSoftmax(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature          # the parameter of the parent DinoFeatureFusion (shared, as the authors)

    def forward(self, x):
        return F.softmax(x / torch.clamp(self.temperature, min=1e-8), dim=1)


class DinoFeatureFusion(nn.Module):
    """Two DINOv2 feature maps -> their mix with two softmax weights from an MLP on the pooled features."""

    def __init__(self, dino_dim=1536):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.temperature = nn.Parameter(torch.ones(1))
        self.gate_network = nn.Sequential(
            nn.Linear(dino_dim * 2, dino_dim), nn.PReLU(dino_dim),
            nn.Linear(dino_dim, 512), nn.PReLU(512),
            nn.Linear(512, 2), TemperatureSoftmax(self.temperature))

    def forward(self, f1, f2):
        pooled = torch.cat([self.global_pool(f1).squeeze(-1).squeeze(-1),
                            self.global_pool(f2).squeeze(-1).squeeze(-1)], dim=1)
        w = self.gate_network(pooled)
        return f1 * w[:, 0:1].view(-1, 1, 1, 1) + f2 * w[:, 1:2].view(-1, 1, 1, 1)


class DRAdaptation(nn.Module):
    def __init__(self, dino_dim=1536, restore_dim=48):
        super().__init__()
        self.adaptation = nn.Sequential(
            nn.Conv2d(dino_dim, restore_dim * 16, kernel_size=3, padding=1),
            nn.PReLU(restore_dim * 16),
            nn.Conv2d(restore_dim * 16, restore_dim * 8, kernel_size=1))

    def forward(self, dino_feat):
        return self.adaptation(dino_feat)


class DinoRestoreFeatureFusion(nn.Module):
    def __init__(self, dim, bias):
        super().__init__()
        self.reduce_chan = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

    def forward(self, dino_feat, restore_feat):
        return self.reduce_chan(torch.cat([dino_feat, restore_feat], dim=1)) + restore_feat
