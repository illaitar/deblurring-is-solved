"""The layers of MT-RNN (mtrnn.py of the authors): conv + LeakyReLU(0.1), plain conv, transposed-conv upsampling,
the residual block and the fixed mean shift. nn.Sequential indices kept so the weights keep the authors' names."""
import torch.nn as nn


def conv(cin, cout, kernel_size=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, (kernel_size - 1) // 2), nn.LeakyReLU(0.1, True))


def conv_norelu(cin, cout, kernel_size=3, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel_size, stride, (kernel_size - 1) // 2))


def upconv(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.LeakyReLU(0.1, True))


class ResnetBlock(nn.Module):
    def __init__(self, c, kernel_size=3):
        super().__init__()
        p = (kernel_size - 1) // 2
        self.stem = nn.Sequential(nn.Conv2d(c, c, kernel_size, 1, p), nn.LeakyReLU(0.1, True),
                                  nn.Conv2d(c, c, kernel_size, 1, p))

    def forward(self, x):
        return self.stem(x) + x


class MeanShift(nn.Conv2d):
    """1x1 conv that subtracts (sub_mean) or adds (add_mean) 255 * the DIV2K mean; its weights come from the checkpoint."""

    def __init__(self):
        super().__init__(3, 3, kernel_size=1)
        for p in self.parameters():
            p.requires_grad = False
