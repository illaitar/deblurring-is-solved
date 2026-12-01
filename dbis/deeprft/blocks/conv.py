"""DO-Conv at inference (the authors' DOConv2d_eval: one plain kernel, stored as `W`) and BasicConv (conv + ReLU)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DOConv2d(nn.Module):
    """Convolution without bias whose kernel is the parameter `W` [out, in, k, k] (the folded DO-Conv kernel)."""

    def __init__(self, cin, cout, k, stride=1, padding=0):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.W = nn.Parameter(torch.empty(cout, cin, k, k))

    def forward(self, x):
        return F.conv2d(x, self.W, None, self.stride, self.padding)


class BasicConv(nn.Module):
    """BasicConv_do_eval of the authors: DOConv2d (or ConvTranspose2d, no bias), then ReLU if relu."""

    def __init__(self, cin, cout, kernel_size, stride=1, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(cin, cout, kernel_size, stride=stride, padding=kernel_size // 2 - 1, bias=False)]
        else:
            layers = [DOConv2d(cin, cout, kernel_size, stride, kernel_size // 2)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
