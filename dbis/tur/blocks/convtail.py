"""The convolutional tail of TransWeather (convprojection of transweather_model.py, ConvLayer / UpsampleConvLayer /
ResidualBlock of base_networks.py): transposed-conv upsampling with skip additions from the encoder."""
import torch.nn as nn
import torch.nn.functional as F


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride, padding):
        super().__init__()
        self.conv2d = nn.Conv2d(cin, cout, kernel_size, stride, padding)

    def forward(self, x):
        return self.conv2d(x)


class UpsampleConvLayer(nn.Module):
    def __init__(self, cin, cout, kernel_size=4, stride=2):
        super().__init__()
        self.conv2d = nn.ConvTranspose2d(cin, cout, kernel_size, stride=stride, padding=1)

    def forward(self, x):
        return self.conv2d(x)


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = ConvLayer(c, c, 3, 1, 1)
        self.conv2 = ConvLayer(c, c, 3, 1, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.conv2(self.relu(self.conv1(x))) * 0.1 + x


def _match(y, ref):
    """The authors' crop of one row / column when the upsampled map is larger than the skip (F.pad with -1)."""
    dh, dw = y.shape[2] != ref.shape[2], y.shape[3] != ref.shape[3]
    if dh or dw:
        y = F.pad(y, (0, -int(dw), 0, -int(dh)))
    return y


class convprojection(nn.Module):
    def __init__(self):
        super().__init__()
        self.convd32x = UpsampleConvLayer(512, 512)
        self.convd16x = UpsampleConvLayer(512, 320)
        self.dense_4 = nn.Sequential(ResidualBlock(320))
        self.convd8x = UpsampleConvLayer(320, 128)
        self.dense_3 = nn.Sequential(ResidualBlock(128))
        self.convd4x = UpsampleConvLayer(128, 64)
        self.dense_2 = nn.Sequential(ResidualBlock(64))
        self.convd2x = UpsampleConvLayer(64, 16)
        self.dense_1 = nn.Sequential(ResidualBlock(16))
        self.convd1x = UpsampleConvLayer(16, 8)
        # conv_output of the authors' class is never used in forward and is absent from the checkpoint: left out

    def forward(self, x1, x2):
        res16x = self.convd16x(_match(self.convd32x(x2), x1[3]) + x1[3])
        res8x = self.convd8x(self.dense_4(_match(res16x, x1[2])) + x1[2])
        res4x = self.convd4x(self.dense_3(res8x) + x1[1])
        res2x = self.convd2x(self.dense_2(res4x) + x1[0])
        return self.convd1x(self.dense_1(res2x))
