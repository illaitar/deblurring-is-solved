"""The residual block of MSSNet (conv-PReLU-conv + skip, as MPRNet without attention) and its 'same' conv."""
import torch.nn as nn


def conv(cin, cout, k, bias=False, stride=1):
    return nn.Conv2d(cin, cout, k, padding=k // 2, bias=bias, stride=stride)


class ResBlock(nn.Module):
    """x + conv(act(conv(x))). act is one PReLU shared by the whole network, as in the authors' code."""

    def __init__(self, wf, kernel_size, act, bias=False):
        super().__init__()
        self.body = nn.Sequential(conv(wf, wf, kernel_size, bias), act, conv(wf, wf, kernel_size, bias))

    def forward(self, x):
        return self.body(x) + x
