"""BasicConv of IRNeXt: conv (or transposed conv) and optional GELU, in .main as the authors name it."""
import torch.nn as nn


class BasicConv(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, bias=True, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(cin, cout, kernel_size, padding=kernel_size // 2 - 1, stride=stride, bias=bias)]
        else:
            layers = [nn.Conv2d(cin, cout, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)]
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
