"""The three-level U-Net of one MSSNet stage: Encoder (with the cross-stage feature fusion, csff) and Decoder."""
import torch.nn as nn

from .resample import DownSample, SkipUpSample
from .resblock import ResBlock


class Encoder(nn.Module):
    def __init__(self, wf, scale, vscale, kernel_size, act, bias, csff):
        super().__init__()
        c = (wf, wf + scale, wf + scale + vscale)
        for i in range(3):
            setattr(self, f"encoder_level{i + 1}",
                    nn.Sequential(*[ResBlock(c[i], kernel_size, act, bias) for _ in range(2)]))
        self.down12 = DownSample(c[0], scale)
        self.down23 = DownSample(c[1], vscale)
        self.csff = csff
        if csff:
            for i in range(3):
                setattr(self, f"csff_enc{i + 1}", nn.Conv2d(c[i], c[i], 1, bias=bias))
                setattr(self, f"csff_dec{i + 1}", nn.Conv2d(c[i], c[i], 1, bias=bias))

    def forward(self, x, enc=None, dec=None):
        fuse = enc is not None and dec is not None
        outs = []
        for i in range(3):
            if i:
                x = (self.down12, self.down23)[i - 1](x)
            x = getattr(self, f"encoder_level{i + 1}")(x)
            if fuse:
                x = x + getattr(self, f"csff_enc{i + 1}")(enc[i]) + getattr(self, f"csff_dec{i + 1}")(dec[i])
            outs.append(x)
        return outs


class Decoder(nn.Module):
    def __init__(self, wf, scale, vscale, kernel_size, act, bias):
        super().__init__()
        c = (wf, wf + scale, wf + scale + vscale)
        for i in range(3):
            setattr(self, f"decoder_level{i + 1}",
                    nn.Sequential(*[ResBlock(c[i], kernel_size, act, bias) for _ in range(2)]))
        self.skip_attn1 = ResBlock(c[0], kernel_size, act, bias)
        self.skip_attn2 = ResBlock(c[1], kernel_size, act, bias)
        self.up32 = SkipUpSample(c[1], vscale)
        self.up21 = SkipUpSample(c[0], scale)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)
        dec2 = self.decoder_level2(self.up32(dec3, self.skip_attn2(enc2)))
        dec1 = self.decoder_level1(self.up21(dec2, self.skip_attn1(enc1)))
        return [dec1, dec2, dec3]
