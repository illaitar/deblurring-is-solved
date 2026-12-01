"""The DMPHN 1-2-4 restoration network of Motion-ETR: Encoder, the trajectory-guided Decoder (deformable convolutions
whose sampling points follow the predicted exposure trajectory) and DMPHN_decoder_offset_001 (three levels)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .resblocks import _res2


class ModulatedDeformConv(nn.Module):
    """DCN_v2 ModulatedDeformConv as Motion-ETR calls it: forward(x, offset), mask of ones. The same op as
    torchvision.ops.deform_conv2d (offset channel 2k = dy, 2k+1 = dx of tap k, bilinear, zeros outside)."""

    def __init__(self, cin, cout, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.empty(cout, cin, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.empty(cout))

    def forward(self, x, offset):
        return torchvision.ops.deform_conv2d(x, offset, self.weight, self.bias, stride=self.stride,
                                             padding=self.padding)


def offset_modulation(offset, ratio):
    """15 trajectory points -> the 9 central ones as 3x3 deformable offsets (x block, then y block), scaled by ratio,
    minus the regular grid (as the authors write it)."""
    b, _, h, w = offset.shape
    crop = offset.view(b, -1, 2, h, w)[:, 3:12]
    xy = torch.cat([crop[:, :, 0], crop[:, :, 1]], 1) * ratio
    r = torch.arange(-1, 2, device=offset.device)
    xv, yv = torch.meshgrid(r, r, indexing="ij")
    grid = torch.cat((xv.reshape(-1), yv.reshape(-1))).view(1, -1, 1, 1).to(xy.dtype)
    return xy - grid


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 32, 3, padding=1)
        self.layer2, self.layer3 = _res2(32), _res2(32)
        self.layer5 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.layer6, self.layer7 = _res2(64), _res2(64)
        self.layer9 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.layer10, self.layer11 = _res2(128), _res2(128)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x) + x
        x = self.layer3(x) + x
        x = self.layer5(x)
        x = self.layer6(x) + x
        x = self.layer7(x) + x
        x = self.layer9(x)
        x = self.layer10(x) + x
        return self.layer11(x) + x


class Decoder_offset001(nn.Module):
    def __init__(self):
        super().__init__()
        self.ratio_3 = nn.Parameter(torch.empty(()), requires_grad=False)     # 0.08 in the checkpoint
        self.dcn_5_0, self.dcn_5_1 = ModulatedDeformConv(32, 32), ModulatedDeformConv(32, 32)
        self.dcn_6_0, self.dcn_6_1 = ModulatedDeformConv(32, 32), ModulatedDeformConv(32, 32)
        self.layer13, self.layer14 = _res2(128), _res2(128)
        self.layer16 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.layer17, self.layer18 = _res2(64), _res2(64)
        self.layer20 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.layer24 = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x, offset):
        off = offset_modulation(offset, self.ratio_3)
        x = self.layer13(x) + x
        x = self.layer14(x) + x
        x = self.layer16(x)
        x = self.layer17(x) + x
        x = self.layer18(x) + x
        x = self.layer20(x)
        x = x + self.dcn_5_1(F.relu(self.dcn_5_0(x, off)), off)
        x = x + self.dcn_6_1(F.relu(self.dcn_6_0(x, off)), off)
        return self.layer24(x)


class DMPHN_decoder_offset_001(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_lv1, self.encoder_lv2, self.encoder_lv3 = Encoder(), Encoder(), Encoder()
        self.decoder_lv1, self.decoder_lv2, self.decoder_lv3 = Decoder_offset001(), Decoder_offset001(), Decoder_offset001()

    def forward(self, img, off):
        h, w = img.shape[-2:]
        h2, w2 = int(h / 2), int(w / 2)
        i21, i22 = img[:, :, :h2], img[:, :, h2:]
        o21, o22 = off[:, :, :h2], off[:, :, h2:]
        f31, f32 = self.encoder_lv3(i21[..., :w2]), self.encoder_lv3(i21[..., w2:])
        f33, f34 = self.encoder_lv3(i22[..., :w2]), self.encoder_lv3(i22[..., w2:])
        top, bot = torch.cat((f31, f32), 3), torch.cat((f33, f34), 3)
        f3 = torch.cat((top, bot), 2)
        r3t, r3b = self.decoder_lv3(top, o21), self.decoder_lv3(bot, o22)
        f2 = torch.cat((self.encoder_lv2(i21 + r3t), self.encoder_lv2(i22 + r3b)), 2) + f3
        r2 = self.decoder_lv2(f2, off)
        f1 = self.encoder_lv1(img + r2) + f2
        return img + self.decoder_lv1(f1, off)
