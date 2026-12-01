"""The one building block of DBN: a convolution (or transposed convolution) followed by BatchNorm2d (eps 1e-3), as an
nn.Sequential so the weights keep the authors' names (<name>.0.weight, <name>.1.running_mean, ...)."""
import torch.nn as nn

EPS = 1e-3


def conv_bn(cin, cout, k=3, stride=1, padding=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, padding), nn.BatchNorm2d(cout, EPS))


def deconv_bn(cin, cout):
    """x2 upsampling: ConvTranspose2d(4, stride 2, padding 1) + BatchNorm2d."""
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout, EPS))
