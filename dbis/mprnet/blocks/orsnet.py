"""Stage 3 of MPRNet: the original-resolution subnetwork (ORSNet) of original-resolution blocks (ORB)."""
import torch.nn as nn

from .cab import CAB, conv
from .resample import UpSample


class ORB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, num_cab):
        super().__init__()
        self.body = nn.Sequential(*[CAB(n_feat, kernel_size, reduction, bias, act) for _ in range(num_cab)],
                                  conv(n_feat, n_feat, kernel_size))

    def forward(self, x):
        return self.body(x) + x


class ORSNet(nn.Module):
    def __init__(self, n_feat, so, kernel_size, reduction, act, bias, s, num_cab):
        super().__init__()
        c = n_feat + so
        self.orb1 = ORB(c, kernel_size, reduction, act, bias, num_cab)
        self.orb2 = ORB(c, kernel_size, reduction, act, bias, num_cab)
        self.orb3 = ORB(c, kernel_size, reduction, act, bias, num_cab)
        self.up_enc1, self.up_dec1 = UpSample(n_feat, s), UpSample(n_feat, s)
        self.up_enc2 = nn.Sequential(UpSample(n_feat + s, s), UpSample(n_feat, s))
        self.up_dec2 = nn.Sequential(UpSample(n_feat + s, s), UpSample(n_feat, s))
        for i in range(3):
            setattr(self, f"conv_enc{i + 1}", nn.Conv2d(n_feat, c, 1, bias=bias))
            setattr(self, f"conv_dec{i + 1}", nn.Conv2d(n_feat, c, 1, bias=bias))

    def forward(self, x, enc, dec):
        x = self.orb1(x)
        x = x + self.conv_enc1(enc[0]) + self.conv_dec1(dec[0])
        x = self.orb2(x)
        x = x + self.conv_enc2(self.up_enc1(enc[1])) + self.conv_dec2(self.up_dec1(dec[1]))
        x = self.orb3(x)
        return x + self.conv_enc3(self.up_enc2(enc[2])) + self.conv_dec3(self.up_dec2(dec[2]))
