"""The recurrent multi-scale U-Net cell of RNN-MBP (model/RNN-MBP.py: shallow_cell, Encoder, Decoder) and the
temporal feature refinement TFR. The authors' Encoder is MBPEncoder here (the name is free: weights follow the
attribute names)."""
import torch.nn as nn

from .attention import CAB, CABs
from .common import DownSample, SkipUpSample, UpSample, conv


class ShallowCell(nn.Module):
    """Per-frame features: conv 3 -> n_feats, one CAB (the authors' shallow_cell)."""

    def __init__(self, n_feats):
        super().__init__()
        act = nn.PReLU()
        self.shallow_feat = nn.Sequential(conv(3, n_feats, 3, bias=False), CAB(n_feats, 3, 4, bias=False, act=act))

    def forward(self, x):
        return self.shallow_feat(x)


class MBPEncoder(nn.Module):
    """Three-scale encoder; from the second step on, the previous step's encoder and decoder outputs enter every
    scale through 1x1 convs (skip_enc*, skip_dec*)."""

    def __init__(self, n_feat, kernel_size=3, reduction=4, bias=False):
        super().__init__()
        s = int(n_feat / 2)
        act = nn.PReLU()
        cab = lambda c: CAB(c, kernel_size, reduction, bias=bias, act=act)  # noqa: E731
        self.encoder_level1 = nn.Sequential(*[cab(n_feat) for _ in range(2)])
        self.encoder_level2 = nn.Sequential(*[cab(n_feat + s) for _ in range(2)])
        self.encoder_level3 = nn.Sequential(*[cab(n_feat + 2 * s) for _ in range(2)])
        self.down12 = DownSample(n_feat, s)
        self.down23 = DownSample(n_feat + s, s)
        for name in ("skip_enc", "skip_dec"):
            for i, c in enumerate((n_feat, n_feat + s, n_feat + 2 * s), 1):
                setattr(self, f"{name}{i}", nn.Conv2d(c, c, kernel_size=1, bias=bias))

    def forward(self, x, encoder_outs=None, decoder_outs=None):
        rec = encoder_outs is not None and decoder_outs is not None
        enc1 = self.encoder_level1(x)
        if rec:
            enc1 = enc1 + self.skip_enc1(encoder_outs[0]) + self.skip_dec1(decoder_outs[0])
        enc2 = self.encoder_level2(self.down12(enc1))
        if rec:
            enc2 = enc2 + self.skip_enc2(encoder_outs[1]) + self.skip_dec2(decoder_outs[1])
        enc3 = self.encoder_level3(self.down23(enc2))
        if rec:
            enc3 = enc3 + self.skip_enc3(encoder_outs[2]) + self.skip_dec3(decoder_outs[2])
        return [enc1, enc2, enc3]


class MBPDecoder(nn.Module):
    def __init__(self, n_feat, kernel_size=3, reduction=4, bias=False):
        super().__init__()
        s = int(n_feat / 2)
        act = nn.PReLU()
        cab = lambda c: CAB(c, kernel_size, reduction, bias=bias, act=act)  # noqa: E731
        self.decoder_level1 = nn.Sequential(*[cab(n_feat) for _ in range(2)])
        self.decoder_level2 = nn.Sequential(*[cab(n_feat + s) for _ in range(2)])
        self.decoder_level3 = nn.Sequential(*[cab(n_feat + 2 * s) for _ in range(2)])
        self.skip_attn1 = cab(n_feat)
        self.skip_attn2 = cab(n_feat + s)
        self.up21 = SkipUpSample(n_feat, s)
        self.up32 = SkipUpSample(n_feat + s, s)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)
        dec2 = self.decoder_level2(self.up32(dec3, self.skip_attn2(enc2)))
        dec1 = self.decoder_level1(self.up21(dec2, self.skip_attn1(enc1)))
        return [dec1, dec2, dec3]


class TFR(nn.Module):
    """Temporal feature refinement: three CABs stages fed by the (forward + backward) encoder and decoder outputs."""

    def __init__(self, n_feat, kernel_size, reduction, act, bias, scale_unetfeats, num_cab):
        super().__init__()
        s = scale_unetfeats
        self.orb1 = CABs(n_feat, kernel_size, reduction, act, bias, num_cab)
        self.orb2 = CABs(n_feat, kernel_size, reduction, act, bias, num_cab)
        self.orb3 = CABs(n_feat, kernel_size, reduction, act, bias, num_cab)
        self.up_enc1 = UpSample(n_feat, s)
        self.up_dec1 = UpSample(n_feat, s)
        self.up_enc2 = nn.Sequential(UpSample(n_feat + s, s), UpSample(n_feat, s))
        self.up_dec2 = nn.Sequential(UpSample(n_feat + s, s), UpSample(n_feat, s))
        for name in ("conv_enc", "conv_dec"):
            for i in (1, 2, 3):
                setattr(self, f"{name}{i}", nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias))

    def forward(self, x, encoder_outs, decoder_outs):
        x = self.orb1(x)
        x = x + self.conv_enc1(encoder_outs[0]) + self.conv_dec1(decoder_outs[0])
        x = self.orb2(x)
        x = x + self.conv_enc2(self.up_enc1(encoder_outs[1])) + self.conv_dec2(self.up_dec1(decoder_outs[1]))
        x = self.orb3(x)
        x = x + self.conv_enc3(self.up_enc2(encoder_outs[2])) + self.conv_dec3(self.up_dec2(decoder_outs[2]))
        return x
