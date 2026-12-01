"""Adaptive mixup of MSFS-Net (from AECR-Net): sigmoid(w) * a + (1 - sigmoid(w)) * b with one learned scalar w."""
import torch
import torch.nn as nn


class Mix(nn.Module):
    def __init__(self, m=-0.8):
        super().__init__()
        self.w = nn.Parameter(torch.full((1,), float(m)))

    def forward(self, a, b):
        f = torch.sigmoid(self.w)
        return a * f.expand_as(a) + b * (1 - f.expand_as(b))
