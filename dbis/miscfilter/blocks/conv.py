"""BasicConv of MISCFilter (models/layers.py BasicConv_do): a conv (the authors' DO-Conv, folded into a plain Conv2d
by fold(); key main.0.weight) or a ConvTranspose2d, then an optional ReLU. No norm and no bias are used in this net."""
import torch.nn as nn


class BasicConv(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride=1, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(cin, cout, kernel_size, stride=stride, padding=kernel_size // 2 - 1,
                                         bias=False)]
        else:
            layers = [nn.Conv2d(cin, cout, kernel_size, stride=stride, padding=kernel_size // 2, bias=False)]
        if relu:
            layers.append(nn.ReLU(inplace=True))
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
