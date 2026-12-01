"""The U-Net encoder (with cross-stage feature fusion, CSFF) and decoder of MPRNet's stages 1 and 2."""
import torch.nn as nn

from .cab import CAB
from .resample import DownSample, SkipUpSample


class Encoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, s, csff):
        super().__init__()
        c = (n_feat, n_feat + s, n_feat + 2 * s)
        for i in range(3):
            setattr(self, f"encoder_level{i + 1}",
                    nn.Sequential(*[CAB(c[i], kernel_size, reduction, bias, act) for _ in range(2)]))
        self.down12, self.down23 = DownSample(c[0], s), DownSample(c[1], s)
        if csff:
            for i in range(3):
                setattr(self, f"csff_enc{i + 1}", nn.Conv2d(c[i], c[i], 1, bias=bias))
                setattr(self, f"csff_dec{i + 1}", nn.Conv2d(c[i], c[i], 1, bias=bias))

    def forward(self, x, encoder_outs=None, decoder_outs=None):
        fuse = encoder_outs is not None and decoder_outs is not None
        outs = []
        for i, down in enumerate((self.down12, self.down23, None)):
            x = getattr(self, f"encoder_level{i + 1}")(x)
            if fuse:
                x = x + getattr(self, f"csff_enc{i + 1}")(encoder_outs[i]) + getattr(self, f"csff_dec{i + 1}")(decoder_outs[i])
            outs.append(x)
            if down is not None:
                x = down(x)
        return outs


class Decoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, s):
        super().__init__()
        c = (n_feat, n_feat + s, n_feat + 2 * s)
        for i in range(3):
            setattr(self, f"decoder_level{i + 1}",
                    nn.Sequential(*[CAB(c[i], kernel_size, reduction, bias, act) for _ in range(2)]))
        self.skip_attn1 = CAB(c[0], kernel_size, reduction, bias, act)
        self.skip_attn2 = CAB(c[1], kernel_size, reduction, bias, act)
        self.up21, self.up32 = SkipUpSample(c[0], s), SkipUpSample(c[1], s)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)
        dec2 = self.decoder_level2(self.up32(dec3, self.skip_attn2(enc2)))
        dec1 = self.decoder_level1(self.up21(dec2, self.skip_attn1(enc1)))
        return [dec1, dec2, dec3]
