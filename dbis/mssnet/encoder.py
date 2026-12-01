"""The encoder of MSSNet: scales 1 and 2 (all their stages), the scale-3 shallow features and fusion, and the stages
of scale 3 up to the encoder of the last one. The full network (net.py) adds the last decoder and the tail, so every
module keeps the authors' name in the weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.resample import ScaleUpSample, up2
from .blocks.resblock import ResBlock, conv
from .blocks.unet import Decoder, Encoder


class MSSNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1], H and W multiples of 8) -> the features of the last encoder E3_3 at 1/1
    (wf ch), 1/2 (wf + scale), 1/4 (wf + scale + vscale)."""
    mult = 8

    def __init__(self, wf=54, scale=42, vscale=42, kernel_size=3, bias=False, **_):
        super().__init__()
        act = nn.PReLU()
        k, b = kernel_size, bias
        unet = lambda csff: (Encoder(wf, scale, vscale, k, act, b, csff), Decoder(wf, scale, vscale, k, act, b))
        self.shallow_feat1 = nn.Sequential(conv(12, wf, k, b), ResBlock(wf, k, act, b))
        self.E1_1, self.D1_1 = unet(False)
        self.shallow_feat2 = nn.Sequential(conv(12, wf, k, b), ResBlock(wf, k, act, b))
        self.up_scale1_feat = ScaleUpSample(wf)
        self.fusion12 = conv(2 * wf, wf, k, b)
        self.E2_1, self.D2_1 = unet(True)
        self.E2_2, self.D2_2 = unet(True)
        self.shallow_feat3 = nn.Sequential(conv(3, wf, k, b), ResBlock(wf, k, act, b))
        self.up_scale2_feat = ScaleUpSample(wf)
        self.fusion23 = conv(2 * wf, wf, k, b)
        self.E3_1, self.D3_1 = unet(True)
        self.E3_2, self.D3_2 = unet(True)
        self.E3_3 = Encoder(wf, scale, vscale, k, act, b, True)
        c = (wf, wf + scale, wf + scale + vscale)
        self.feature_info = [{"num_chs": c[i], "reduction": 2 ** i, "module": "E3_3"} for i in range(3)]

    def encode(self, s3):
        s2 = F.interpolate(s3, scale_factor=0.5, mode="bilinear", align_corners=True)
        e = self.E1_1(self.shallow_feat1(F.pixel_unshuffle(s2, 2)))
        d = self.D1_1(e)
        f = self.fusion12(torch.cat([self.shallow_feat2(F.pixel_unshuffle(s3, 2)), self.up_scale1_feat(d[0])], 1))
        e = self.E2_1(f, [up2(t) for t in e], [up2(t) for t in d])
        d = self.D2_1(e)
        e = self.E2_2(d[0], e, d)
        d = self.D2_2(e)
        f = self.fusion23(torch.cat([self.shallow_feat3(s3), self.up_scale2_feat(d[0])], 1))
        e = self.E3_1(f, [up2(t) for t in e], [up2(t) for t in d])
        d = self.D3_1(e)
        e = self.E3_2(d[0], e, d)
        d = self.D3_2(e)
        return self.E3_3(d[0], e, d)

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate"))
