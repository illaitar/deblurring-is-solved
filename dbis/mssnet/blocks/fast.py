"""The inference path of dbisf-MSSNet* (MSSNet(fast=True)): the network of dbis with the same weights, computed with
cheaper kernels.

- Channel widths padded with zeros to sizes cuDNN's tensor-core kernels like (MSSNet 54 / 96 / 138 -> 64 / 96 / 144,
  MSSNet-small 20 / 60 / 100 -> 20 / 64 / 104 by default; `widths`). The padded channels of every feature map stay
  exactly zero (zero weights in and out, PReLU(0) = 0, bilinear resizing of zeros is zero), so the function is the same;
  a 3x3 conv at 1280x720 with 54 channels takes 1.17 ms in float16 channels_last, with 64 channels 0.37 ms.
- Weights: copies in the compute precision (float16 under autocast, else float32), channels_last, made once per device
  and precision as non-persistent buffers of a submodule (FastWeights): the state dict stays the one of dbis and the
  forward has no weight casts. Activations in channels_last.
- Resizing and 1x1 convs commuted where both are linear (exact up to rounding): SkipUpSample and ScaleUpSample apply
  their 1x1 conv before the bilinear x2 (at a quarter of the pixels), and the cross-stage fusions that enter a finer
  scale (csff of E2_1 and E3_1) are computed at the coarse scale and upsampled once: up2(Ce e + Cd d) instead of
  Ce up2(e) + Cd up2(d).
- The training-only tails are not built (as in dbis). The last residual is added to the float32 input, as under the
  authors' autocast.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _up2(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def _down2(x):
    return F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)


class FastWeights(nn.Module):
    """The weights of one MSSNet in one precision and layout, zero-padded to `widths` (one width per U-Net level)."""

    def __init__(self, net, dtype, widths):
        super().__init__()
        self._dtype = dtype
        self._fmt = torch.channels_last
        wf, c2, c3 = net.c_levels
        self.widths = tuple(widths)
        self.cmap = {wf: self.widths[0], c2: self.widths[1], c3: self.widths[2]}
        self.real = (wf, c2, c3)
        self.prelu = None
        for name, p in net.named_parameters():
            if p.dim() == 1:                                 # the one PReLU of the network
                self.register_buffer("prelu_w", p.detach().to(dtype), persistent=False)
                continue
            self.register_buffer(self.key(name), self._pad(name, p.detach()), persistent=False)

    @staticmethod
    def key(name):
        return name.replace(".", "__")

    def _pad(self, name, w):
        co, ci, kh, kw = w.shape
        Co = self.cmap.get(co, co)
        wf, W1 = self.real[0], self.widths[0]
        if name.startswith(("fusion12.", "fusion23.")):     # conv over cat([a, b]) of two width-wf maps
            out = w.new_zeros(Co, 2 * W1, kh, kw)
            out[:co, :wf] = w[:, :wf]
            out[:co, W1:W1 + wf] = w[:, wf:]
        else:
            Ci = self.cmap.get(ci, ci) if ci not in (3, 12) else ci
            out = w.new_zeros(Co, Ci, kh, kw)
            out[:co, :ci] = w
        return out.to(self._dtype).contiguous(memory_format=self._fmt)

    def w(self, name):
        return getattr(self, self.key(name) if name.endswith(".weight") else self.key(name + ".weight"))


def _c3(fw, x, name):
    return F.conv2d(x, fw.w(name), None, 1, 1)


def _c1(fw, x, name):
    return F.conv2d(x, fw.w(name), None, 1, 0)


def _rb(fw, x, name):
    t = F.prelu(_c3(fw, x, name + ".body.0"), fw.prelu_w)
    return x + _c3(fw, t, name + ".body.2")


def _level(fw, x, name):
    return _rb(fw, _rb(fw, x, name + ".0"), name + ".1")


def _encoder(fw, pre, x, enc=None, dec=None, up=False):
    outs = []
    for i in range(3):
        if i:
            x = _c1(fw, _down2(x), f"{pre}.down{12 if i == 1 else 23}.down.1")
        x = _level(fw, x, f"{pre}.encoder_level{i + 1}")
        if enc is not None:
            s = _c1(fw, enc[i], f"{pre}.csff_enc{i + 1}") + _c1(fw, dec[i], f"{pre}.csff_dec{i + 1}")
            x = x + (_up2(s) if up else s)
        outs.append(x)
    return outs


def _decoder(fw, pre, outs):
    enc1, enc2, enc3 = outs
    dec3 = _level(fw, enc3, f"{pre}.decoder_level3")
    x = _up2(_c1(fw, dec3, f"{pre}.up32.up.1")) + _rb(fw, enc2, f"{pre}.skip_attn2")
    dec2 = _level(fw, x, f"{pre}.decoder_level2")
    x = _up2(_c1(fw, dec2, f"{pre}.up21.up.1")) + _rb(fw, enc1, f"{pre}.skip_attn1")
    dec1 = _level(fw, x, f"{pre}.decoder_level1")
    return [dec1, dec2, dec3]


def _shallow(fw, x, pre):
    return _rb(fw, _c3(fw, x, pre + ".0"), pre + ".1")


def forward(fw, xp):
    """xp: [B, 3, H, W] float32, H and W multiples of 8 -> the output, float32 (residual added to the float32 input)."""
    dt, fmt = fw._dtype, fw._fmt
    s2 = F.interpolate(xp, scale_factor=0.5, mode="bilinear", align_corners=True)
    cv = lambda t: t.to(dt).contiguous(memory_format=fmt)  # noqa: E731
    e = _encoder(fw, "E1_1", _shallow(fw, cv(F.pixel_unshuffle(s2, 2)), "shallow_feat1"))
    d = _decoder(fw, "D1_1", e)
    f = torch.cat([_shallow(fw, cv(F.pixel_unshuffle(xp, 2)), "shallow_feat2"),
                   _up2(_c1(fw, d[0], "up_scale1_feat.scaleUp.1"))], 1)
    f = _c3(fw, f, "fusion12")
    e = _encoder(fw, "E2_1", f, e, d, up=True)
    d = _decoder(fw, "D2_1", e)
    e = _encoder(fw, "E2_2", d[0], e, d)
    d = _decoder(fw, "D2_2", e)
    f = torch.cat([_shallow(fw, cv(xp), "shallow_feat3"), _up2(_c1(fw, d[0], "up_scale2_feat.scaleUp.1"))], 1)
    f = _c3(fw, f, "fusion23")
    e = _encoder(fw, "E3_1", f, e, d, up=True)
    d = _decoder(fw, "D3_1", e)
    e = _encoder(fw, "E3_2", d[0], e, d)
    d = _decoder(fw, "D3_2", e)
    e = _encoder(fw, "E3_3", d[0], e, d)
    d = _decoder(fw, "D3_3", e)
    return _c3(fw, d[0], "tail3_3").float() + xp
