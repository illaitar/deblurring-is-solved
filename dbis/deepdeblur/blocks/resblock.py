"""The residual block of DeepDeblur (src/model/common.py ResBlock): conv k x k, ReLU, conv k x k, plus the input."""
import torch.nn as nn


def conv(cin, cout, k):
    return nn.Conv2d(cin, cout, k, padding=k // 2)


class ResBlock(nn.Module):
    def __init__(self, n_feats=64, kernel_size=5):
        super().__init__()
        self.body = nn.Sequential(conv(n_feats, n_feats, kernel_size), nn.ReLU(True), conv(n_feats, n_feats, kernel_size))

    def forward(self, x):
        return self.body(x) + x
