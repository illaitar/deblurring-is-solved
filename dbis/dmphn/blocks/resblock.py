"""The residual unit of DMPHN: conv 3x3, ReLU, conv 3x3 (the skip is added by the caller, as in the authors' models.py)."""
import torch.nn as nn


def ResBlock(c):
    """nn.Sequential(conv, ReLU, conv): the same indices (0, 2) as the authors' layer2, layer3, ... in models.py."""
    return nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1))
