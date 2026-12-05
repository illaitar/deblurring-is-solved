"""BasicConv (conv or transposed conv, optional ReLU) and ResBlock, as models/layers.py of the authors."""
import torch.nn as nn


class BasicConv(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, bias=True, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(cin, cout, kernel_size, padding=kernel_size // 2 - 1, stride=stride, bias=bias)]
        else:
            layers = [nn.Conv2d(cin, cout, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class ResBlock(nn.Module):
    """bias=False: the bias-free convs of the DeepRFTv3 fork (UniMotionDeblur checkpoint)."""

    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.main = nn.Sequential(BasicConv(cin, cout, 3, 1, bias, relu=True),
                                  BasicConv(cout, cout, 3, 1, bias, relu=False))

    def forward(self, x):
        return self.main(x) + x
