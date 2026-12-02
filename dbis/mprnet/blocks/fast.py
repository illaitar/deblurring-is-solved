"""dbisf-MPRNet: the fast path of MPRNet (net.py, fast=True). Same modules and weights; fast_setup() derives the
buffers below from them, the dbis path is untouched.

- Stage 1 runs its four quarter patches as one batch of 4, its decoder, SAM, stage-2 shallow features, concat12 and
  stage-2 encoder the two halves as one batch of 2 (the authors call them patch by patch). Each patch stays its own
  image, so zero padding at the patch borders and the channel attention's average pool are the authors'.
- Image path in IMG_CH = 8 channels (RGB + 5 zeros, for cuDNN's NHWC kernels): the shallow-feature convs, SAM's conv2 /
  conv3 and the tail get zero-padded weight copies, so the extra channels stay exactly zero.
- SAM's conv1 and conv2 (both 1x1 on the same input) as one conv.
- 1x1 convs moved before bilinear upsampling (both are linear, they commute: exact algebra) and chained 1x1 convs
  merged: the decoder's SkipUpSample convolves at the low resolution; ORSNet's conv_enc/conv_dec and its UpSample
  convs become one 1x1 conv on cat(enc, dec) at the low resolution followed by the upsampling.
- CSFF of the stage-2 encoder (csff_enc(e) + csff_dec(d)) as one 1x1 conv on cat(e, d).
- channels_last for every 4-D weight and activation.
"""
import torch
import torch.nn.functional as F

IMG_CH = 8


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def _cl(x):
    return x.contiguous(memory_format=torch.channels_last)


def _w(m):
    return m.weight.detach().double()


def _mm(*ws):
    """Chain of 1x1 conv weights [o, i, 1, 1], applied right to left -> one [o, i, 1, 1] weight."""
    out = ws[0][:, :, 0, 0]
    for w in ws[1:]:
        out = out @ w[:, :, 0, 0]
    return out[:, :, None, None]


def _reg(m, name, t):
    m.register_buffer(name, _cl(t.float()), persistent=False)


@torch.no_grad()
def setup(net):
    """Build the fast buffers of net (an MPRNet) from its weights (call after loading them)."""
    for i in (1, 2, 3):
        c = getattr(net, f"shallow_feat{i}")[0]
        _reg(c, "w8", F.pad(_w(c), (0, 0, 0, 0, 0, IMG_CH - c.weight.shape[1])))
    _reg(net.tail, "w8", F.pad(_w(net.tail), (0, 0, 0, 0, 0, 0, 0, IMG_CH - net.tail.weight.shape[0])))
    for sam in (net.sam12, net.sam23):
        w2 = F.pad(_w(sam.conv2), (0, 0, 0, 0, 0, 0, 0, IMG_CH - sam.conv2.weight.shape[0]))
        _reg(sam, "w12", torch.cat([_w(sam.conv1), w2]))
        _reg(sam, "w3", F.pad(_w(sam.conv3), (0, 0, 0, 0, 0, IMG_CH - sam.conv3.weight.shape[1])))
    e = net.stage2_encoder
    for i in (1, 2, 3):
        _reg(e, f"wcs{i}", torch.cat([_w(getattr(e, f"csff_enc{i}")), _w(getattr(e, f"csff_dec{i}"))], 1))
    for d in (net.stage1_decoder, net.stage2_decoder):
        _reg(d, "wu21", _w(d.up21.up[1]))
        _reg(d, "wu32", _w(d.up32.up[1]))
    o = net.stage3_orsnet
    _reg(o, "w1", torch.cat([_w(o.conv_enc1), _w(o.conv_dec1)], 1))
    _reg(o, "w2", torch.cat([_mm(_w(o.conv_enc2), _w(o.up_enc1.up[1])), _mm(_w(o.conv_dec2), _w(o.up_dec1.up[1]))], 1))
    _reg(o, "w3", torch.cat([_mm(_w(o.conv_enc3), _w(o.up_enc2[1].up[1]), _w(o.up_enc2[0].up[1])),
                             _mm(_w(o.conv_dec3), _w(o.up_dec2[1].up[1]), _w(o.up_dec2[0].up[1]))], 1))
    for b in ("bias",):          # MPRNet has no conv biases; the fast path relies on that
        for n, m in net.named_modules():
            if isinstance(m, torch.nn.Conv2d) and getattr(m, b) is not None:
                raise ValueError(f"{n} has a bias: the dbisf path of MPRNet assumes none")
    net.to(memory_format=torch.channels_last)


def shallow(seq, x):
    c = seq[0]
    return seq[1](F.conv2d(x, c.w8, None, 1, c.padding))


def sam(m, x, x_img):
    y = F.conv2d(x, m.w12)
    n = x.shape[1]
    img = y[:, n:] + x_img
    return y[:, :n] * torch.sigmoid(F.conv2d(img, m.w3)) + x, img


def encoder(e, x, eo=None, do=None):
    outs = []
    for i, down in enumerate((e.down12, e.down23, None)):
        x = getattr(e, f"encoder_level{i + 1}")(x)
        if eo is not None:
            x = x + F.conv2d(torch.cat([eo[i], do[i]], 1), getattr(e, f"wcs{i + 1}"))
        outs.append(x)
        if down is not None:
            x = down(x)
    return outs


def decoder(d, outs):
    e1, e2, e3 = outs
    d3 = d.decoder_level3(e3)
    d2 = d.decoder_level2(up2(F.conv2d(d3, d.wu32)) + d.skip_attn2(e2))
    d1 = d.decoder_level1(up2(F.conv2d(d2, d.wu21)) + d.skip_attn1(e1))
    return [d1, d2, d3]


def orsnet(o, x, enc, dec):
    x = o.orb1(x)
    x = x + F.conv2d(torch.cat([enc[0], dec[0]], 1), o.w1)
    x = o.orb2(x)
    x = x + up2(F.conv2d(torch.cat([enc[1], dec[1]], 1), o.w2))
    x = o.orb3(x)
    return x + up2(up2(F.conv2d(torch.cat([enc[2], dec[2]], 1), o.w3)))


def q2h(t):
    """[4B, C, h, w] quarter patches (per image TL, TR, BL, BR) -> [2B, C, h, 2w] halves (per image top, bottom)."""
    n, c, h, w = t.shape
    return _cl(t.reshape(n // 2, 2, c, h, w).permute(0, 2, 3, 1, 4).reshape(n // 2, c, h, 2 * w))


def h2f(t):
    """[2B, C, h, W] halves (per image top, bottom) -> [B, C, 2h, W]."""
    n, c, h, w = t.shape
    return _cl(t.reshape(n // 2, 2, c, h, w).permute(0, 2, 1, 3, 4).reshape(n // 2, c, 2 * h, w))


def stage3(net, x3):
    """x3 [B, IMG_CH, H, W] (padded to the multiple of 8, extra channels zero) -> the stage-3 image [B, IMG_CH, H, W]."""
    b, c, H, W = x3.shape
    h, w = H // 2, W // 2
    halves = _cl(x3.reshape(b, c, 2, h, W).permute(0, 2, 1, 3, 4).reshape(2 * b, c, h, W))
    quads = _cl(halves.reshape(2 * b, c, h, 2, w).permute(0, 3, 1, 2, 4).reshape(4 * b, c, h, w))
    f1 = [q2h(t) for t in net.stage1_encoder(shallow(net.shallow_feat1, quads))]
    r1 = decoder(net.stage1_decoder, f1)
    s, _ = sam(net.sam12, r1[0], halves)
    x2 = net.concat12(torch.cat([shallow(net.shallow_feat2, halves), s], 1))
    f2 = [h2f(t) for t in encoder(net.stage2_encoder, x2, f1, r1)]
    r2 = decoder(net.stage2_decoder, f2)
    s3, _ = sam(net.sam23, r2[0], x3)
    x = net.concat23(torch.cat([shallow(net.shallow_feat3, x3), s3], 1))
    x = orsnet(net.stage3_orsnet, x, f2, r2)
    return F.conv2d(x, net.tail.w8, None, 1, net.tail.padding) + x3
