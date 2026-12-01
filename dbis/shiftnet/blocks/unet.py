"""The two U-Nets of Shift-Net+: TFR_UNet (the per-frame refinement U-Net, ten of them) and Encoder2 (the temporal
U-Net of stacked grouped-shift blocks at 1/2 to 1/8 of the frame size). As in the authors' code one PReLU module is
shared by all CABs of one U-Net (its weight appears under every CAB in the state dict)."""
import torch
import torch.nn as nn

from .layers import CAB, DownSample, PixelShufflePack, SkipUpSample, conv
from .shift import Encoder_shift_block


class TFR_UNet(nn.Module):  # noqa: N801 (the authors' name)
    def __init__(self, n_feat0, n_feat=48, kernel_size=3, reduction=4, act=None, bias=False, scale_unetfeats=0):
        super().__init__()
        act = act if act is not None else nn.PReLU()
        s = 12

        def cabs(n, k):
            return nn.Sequential(*[CAB(n, kernel_size, reduction, bias=bias, act=act) for _ in range(k)])

        self.encoder_level1, self.encoder_level2, self.encoder_level3 = cabs(n_feat0, 1), cabs(n_feat0 + s, 3), cabs(n_feat0 + 2 * s, 3)
        self.down12 = DownSample(n_feat0, s)
        self.down23 = DownSample(n_feat0 + s, s)
        self.decoder_level1, self.decoder_level2, self.decoder_level3 = cabs(n_feat0, 1), cabs(n_feat0 + s, 3), cabs(n_feat0 + 2 * s, 3)
        self.skip_attn1 = CAB(n_feat0, kernel_size, reduction, bias=bias, act=act)
        self.skip_attn2 = CAB(n_feat0 + s, kernel_size, reduction, bias=bias, act=act)
        self.up21 = SkipUpSample(n_feat0, s)
        self.up32 = SkipUpSample(n_feat0 + s, s)

    def forward(self, x):
        enc1 = self.encoder_level1(x)
        enc2 = self.encoder_level2(self.down12(enc1))
        enc3 = self.encoder_level3(self.down23(enc2))
        dec3 = self.decoder_level3(enc3)
        dec2 = self.decoder_level2(self.up32(dec3, self.skip_attn2(enc2)))
        return self.decoder_level1(self.up21(dec2, self.skip_attn1(enc1)))


class Encoder2(nn.Module):
    """The temporal U-Net (frames are the batch, so the shift blocks mix neighbouring frames)."""

    def __init__(self, n_features=80, kernel_size=3, reduction=4, bias=False):
        super().__init__()
        n_feat, n_feat0 = n_features, 24
        self.act = act = nn.PReLU()

        def cab(n):
            return CAB(n, kernel_size, reduction, bias=bias, act=act)

        self.encoder_level1, self.encoder_level1_1 = cab(n_feat), cab(n_feat)
        self.encoder_level2, self.encoder_level2_1 = cab(n_feat), cab(n_feat)
        self.encoder_level3, self.encoder_level3_1 = cab(n_feat), cab(n_feat)
        self.concat = cab(n_feat0)
        self.down01 = nn.Sequential(nn.Conv2d(n_feat0, n_feat, 2, 2, 0, bias=False), nn.PReLU())
        self.down12 = DownSample(n_feat, 0)
        self.down23 = DownSample(n_feat, 0)
        for name in ("decoder_level1", "decoder_level1_1", "decoder_level1_2", "decoder_level2", "decoder_level2_1",
                     "decoder_level3", "decoder_level3_1"):
            setattr(self, name, Encoder_shift_block(n_feat, kernel_size, reduction, bias))
        self.skip_attn1, self.skip_attn2 = cab(n_feat), cab(n_feat)
        self.upsample0 = PixelShufflePack(n_feat, n_feat0, 2, upsample_kernel=3)
        self.skip_conv, self.out_conv = cab(n_feat0), cab(n_feat0)
        self.conv_hr0 = conv(n_feat0 * 2, n_feat0, kernel_size, bias=True)
        self.up21 = SkipUpSample(n_feat, 0)
        self.up32 = SkipUpSample(n_feat, 0)

    def forward(self, x):
        x = self.concat(x)
        shortcut = x
        enc11 = self.encoder_level1_1(self.encoder_level1(self.down01(x)))
        enc22 = self.encoder_level2_1(self.encoder_level2(self.down12(enc11)))
        enc33 = self.encoder_level3_1(self.encoder_level3(self.down23(enc22)))
        dec33 = self.decoder_level3_1(self.decoder_level3(enc33))
        x = self.up32(dec33, self.skip_attn2(enc22))
        dec22 = self.decoder_level2_1(self.decoder_level2(x))
        x = self.up21(dec22, self.skip_attn1(enc11))
        dec11 = self.decoder_level1_2(self.decoder_level1_1(self.decoder_level1(x)))
        out = self.conv_hr0(torch.cat((self.upsample0(dec11), self.skip_conv(shortcut)), dim=1))
        return self.out_conv(out)
