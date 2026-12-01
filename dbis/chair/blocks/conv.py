"""BasicConv of ChaIR (models/layers.py): conv or transposed conv, optional BatchNorm, optional GELU."""
import torch.nn as nn


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, norm=False, relu=True, transpose=False):
        super().__init__()
        if bias and norm:
            bias = False
        layers = []
        if transpose:
            layers.append(nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2 - 1,
                                             stride=stride, bias=bias))
        else:
            layers.append(nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2, stride=stride,
                                    bias=bias))
        if norm:
            layers.append(nn.BatchNorm2d(out_channel))
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
