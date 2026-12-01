"""The residual block of both reconstruction U-Nets (CDVD-TSP model/blocks.py ResBlock: ReLU; CDVD-TSPNL
basicsr/archs/blocks.py ResBlock: LeakyReLU 0.1): conv - act - conv, plus the input."""
import torch.nn as nn


def get_same_padding(kernel_size, dilation):
    kernel_size = kernel_size + (kernel_size - 1) * (dilation - 1)
    return (kernel_size - 1) // 2


class ResBlock(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, leaky=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=kernel_size, stride=stride,
                               padding=get_same_padding(kernel_size, dilation), dilation=dilation)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=kernel_size, stride=1,
                               padding=get_same_padding(kernel_size, dilation), dilation=dilation)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True) if leaky else nn.ReLU(inplace=True)
        self.res_translate = None
        if inplanes != planes or stride != 1:
            self.res_translate = nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride)

    def forward(self, x):
        residual = x
        out = self.conv2(self.relu(self.conv1(x)))
        if self.res_translate is not None:
            residual = self.res_translate(residual)
        out += residual
        return out
