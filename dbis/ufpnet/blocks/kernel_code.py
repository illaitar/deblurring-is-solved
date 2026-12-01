"""The kernel-code estimator of UFPNet (the authors' code_extra_mean_var, my_module.py): a small U-Net that gives,
for every pixel, a 19 x 19 code (softmax over the pixels of each code channel) and its uncertainty."""
import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return self.body(x) + x


class EncodingBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.Conv_head = nn.Conv2d(cin, cout, 3, padding=1)
        self.ResBlock1 = ResBlock(cout)
        self.ResBlock2 = ResBlock(cout)
        self.downsample = nn.Conv2d(cout, cout, 3, stride=2, padding=1)

    def forward(self, x):
        skip = torch.relu(self.ResBlock2(self.ResBlock1(self.Conv_head(x))))
        return self.downsample(skip), skip


class ConvMid(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU()]
        for _ in range(4):
            layers += [nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class DecodingBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.Conv_t = nn.ConvTranspose2d(cin, cout, 3, stride=2, padding=1)
        self.Conv_head = nn.Conv2d(2 * cout, cout, 3, padding=1)
        self.ResBlock1 = ResBlock(cout)
        self.ResBlock2 = ResBlock(cout)

    def forward(self, x, skip):
        x = self.Conv_t(x, output_size=list(skip.shape))
        x = self.Conv_head(torch.cat([x, skip], 1))
        return torch.relu(self.ResBlock2(self.ResBlock1(x)))


class ConvTail(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.mean = nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1), nn.ReLU(), nn.Conv2d(cin, cout, 3, padding=1))
        self.var = nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1), nn.ReLU(), nn.Conv2d(cin, cout, 3, padding=1),
                                 nn.Sigmoid())
        self.ks = int(round(cout ** 0.5))

    def forward(self, x):
        m = torch.softmax(self.mean(x), dim=-3)                  # nn.Softmax2d: over the channels
        v = self.var(x)
        b, _, h, w = m.shape
        m = m.reshape(b, self.ks, self.ks, h * w).permute(0, 3, 1, 2)
        v = v.reshape(b, self.ks, self.ks, h * w).permute(0, 3, 1, 2)
        v = v.mean(dim=[2, 3], keepdim=True).repeat(1, 1, self.ks, self.ks)
        return m, v                                              # [B, H*W, ks, ks] each


class KernelCode(nn.Module):
    def __init__(self, ks=19):
        super().__init__()
        self.kernel_size = ks
        self.Encoding_Block1 = EncodingBlock(3, 64)
        self.Encoding_Block2 = EncodingBlock(64, 128)
        self.Conv_mid = ConvMid(128, 256)
        self.Decoding_Block1 = DecodingBlock(256, 128)
        self.Decoding_Block2 = DecodingBlock(128, 64)
        self.Conv_tail = ConvTail(64, ks * ks)

    def forward(self, x):
        x, s1 = self.Encoding_Block1(x)
        x, s2 = self.Encoding_Block2(x)
        x = self.Conv_mid(x)
        x = self.Decoding_Block1(x, s2)
        x = self.Decoding_Block2(x, s1)
        return self.Conv_tail(x)
