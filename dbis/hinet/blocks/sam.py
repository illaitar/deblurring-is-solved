"""Supervised Attention Module between the two stages of HINet (from MPRNet)."""
import torch
import torch.nn as nn


class SAM(nn.Module):
    def __init__(self, n_feat, kernel_size=3, bias=True):
        super().__init__()
        self.conv1 = nn.Conv2d(n_feat, n_feat, kernel_size, padding=kernel_size // 2, bias=bias)
        self.conv2 = nn.Conv2d(n_feat, 3, kernel_size, padding=kernel_size // 2, bias=bias)
        self.conv3 = nn.Conv2d(3, n_feat, kernel_size, padding=kernel_size // 2, bias=bias)

    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        x1 = x1 * torch.sigmoid(self.conv3(img))
        return x1 + x, img
