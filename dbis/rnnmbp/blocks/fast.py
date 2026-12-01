"""dbisf-RNN-MBP: float16 copies of the loaded network, folded, for the fast path of RNNMBP (fast=True).

Made once from the loaded weights (RNNMBP.fast_setup); the state dict of the network is not touched. The algebra is
the same as the authors' up to float rounding:
  - a 1x1 conv without bias commutes with bilinear resampling (both are linear, the conv acts per pixel), so every
    up-sampling + 1x1 conv (UpSample, SkipUpSample) runs the conv at the low resolution first, and DownSample's
    0.5x bilinear (on even sizes: the mean of each 2x2 cell) is an average pool;
  - TFR's chains of 1x1 convs (conv_enc2 . up_enc1, conv_enc3 . up_enc2[1] . up_enc2[0], the same for dec) are
    multiplied into one 1x1 conv at the scale of the input, and the enc and dec terms added before the up-sampling;
  - the first step of a direction has no recurrent input: the skip convs (no bias) of zeros are dropped;
  - the encoders' first level (two CABs at full resolution) sees only the frame's shallow features, not the recurrent
    state: it runs once per frame and direction (FFrame), before the recursion, and is reused by every chunk or
    stream window that holds the frame;
  - the authors' BGR / x - 0.5 / + 0.5 convention: the output flip and + 0.5 cancel the input's, so the output is the
    RGB input plus the reconstruction conv with its output channels flipped.
Float16 weights (no casts per call), channels_last when asked."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _p(w, cl):
    w = w.detach().to(torch.float16).contiguous()
    if cl and w.dim() == 4:
        w = w.contiguous(memory_format=torch.channels_last)
    return nn.Parameter(w, requires_grad=False)


def _mm(*ws):
    """1x1 conv weights applied right to left (ws[-1] first) -> one 1x1 conv weight (float64 product)."""
    m = ws[0].detach().double()[:, :, 0, 0]
    for w in ws[1:]:
        m = m @ w.detach().double()[:, :, 0, 0]
    return m[:, :, None, None].float()


def up2(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def down2(x):
    return F.avg_pool2d(x, 2)


class FCAB(nn.Module):
    """CAB: conv, PReLU, conv, channel attention, residual."""

    def __init__(self, cab, cl):
        super().__init__()
        self.w1, self.w2 = _p(cab.body[0].weight, cl), _p(cab.body[2].weight, cl)
        self.a = _p(cab.body[1].weight, cl)
        self.wd, self.wu = _p(cab.CA.conv_du[0].weight, cl), _p(cab.CA.conv_du[2].weight, cl)

    def forward(self, x):
        y = F.conv2d(F.prelu(F.conv2d(x, self.w1, padding=1), self.a), self.w2, padding=1)
        s = torch.sigmoid(F.conv2d(F.relu(F.conv2d(y.mean((2, 3), keepdim=True), self.wd)), self.wu))
        return y * s + x


class FCABs(nn.Module):
    """CABs (MPRNet's ORB): num_cab CABs, a conv, residual."""

    def __init__(self, m, cl):
        super().__init__()
        self.cabs = nn.Sequential(*[FCAB(c, cl) for c in m.body[:-1]])
        self.w = _p(m.body[-1].weight, cl)

    def forward(self, x):
        return F.conv2d(self.cabs(x), self.w, padding=1) + x


def _seq(cabs, cl):
    return nn.Sequential(*[FCAB(c, cl) for c in cabs])


class FShallow(nn.Module):
    """shallow_cell on an RGB frame in [0, 1], float32 (the authors' BGR, x - 0.5 inside, then float16), h and w
    multiples of 4."""

    def __init__(self, m, cl):
        super().__init__()
        self.w = _p(m.shallow_feat[0].weight, cl)
        self.cab = FCAB(m.shallow_feat[1], cl)

    def forward(self, x):
        return self.cab(F.conv2d((x.flip(-3) - 0.5).to(self.w.dtype), self.w, padding=1))


class FCell(nn.Module):
    """One step of one direction: MBPEncoder + MBPDecoder. pre(feat) is the state-free first encoder level;
    forward(p, e, d) with p = pre(feat) and e, d the previous step's three scales (None at the first step) -> (e, d)."""

    def __init__(self, enc, dec, cl):
        super().__init__()
        self.l1, self.l2, self.l3 = (_seq(getattr(enc, f"encoder_level{i}"), cl) for i in (1, 2, 3))
        self.d12, self.d23 = _p(enc.down12.down[1].weight, cl), _p(enc.down23.down[1].weight, cl)
        self.se = nn.ParameterList([_p(getattr(enc, f"skip_enc{i}").weight, cl) for i in (1, 2, 3)])
        self.sd = nn.ParameterList([_p(getattr(enc, f"skip_dec{i}").weight, cl) for i in (1, 2, 3)])
        self.m1, self.m2, self.m3 = (_seq(getattr(dec, f"decoder_level{i}"), cl) for i in (1, 2, 3))
        self.a1, self.a2 = FCAB(dec.skip_attn1, cl), FCAB(dec.skip_attn2, cl)
        self.u21, self.u32 = _p(dec.up21.up[1].weight, cl), _p(dec.up32.up[1].weight, cl)

    def _skip(self, x, i, e, d):
        if e is None:
            return x
        return x + F.conv2d(e[i], self.se[i]) + F.conv2d(d[i], self.sd[i])

    def pre(self, feat):
        return self.l1(feat)

    def forward(self, p, e=None, d=None):
        e1 = self._skip(p, 0, e, d)
        e2 = self._skip(self.l2(F.conv2d(down2(e1), self.d12)), 1, e, d)
        e3 = self._skip(self.l3(F.conv2d(down2(e2), self.d23)), 2, e, d)
        d3 = self.m3(e3)
        d2 = self.m2(up2(F.conv2d(d3, self.u32)) + self.a2(e2))
        d1 = self.m1(up2(F.conv2d(d2, self.u21)) + self.a1(e1))
        return (e1, e2, e3), (d1, d2, d3)


class FFrame(nn.Module):
    """What a frame needs before the recursion: forward(x) -> (feat, fwd.pre(feat), bwd.pre(feat))."""

    def __init__(self, shallow, fwd, bwd):
        super().__init__()
        self.shallow, self.fl1, self.bl1 = shallow, fwd.l1, bwd.l1

    def forward(self, x):
        f = self.shallow(x)
        return f, self.fl1(f), self.bl1(f)


class FHead(nn.Module):
    """TFR + reconstruction of one frame: forward(feat, x, ef, eb, df, db) -> the RGB output, float32 (x: the RGB
    input in float32; the residual is added in float32, as under the authors' autocast)."""

    def __init__(self, tfr, recons, cl):
        super().__init__()
        self.orb1, self.orb2, self.orb3 = FCABs(tfr.orb1, cl), FCABs(tfr.orb2, cl), FCABs(tfr.orb3, cl)
        self.ce1, self.cd1 = _p(tfr.conv_enc1.weight, cl), _p(tfr.conv_dec1.weight, cl)
        self.ce2 = _p(_mm(tfr.conv_enc2.weight, tfr.up_enc1.up[1].weight), cl)
        self.cd2 = _p(_mm(tfr.conv_dec2.weight, tfr.up_dec1.up[1].weight), cl)
        self.ce3 = _p(_mm(tfr.conv_enc3.weight, tfr.up_enc2[1].up[1].weight, tfr.up_enc2[0].up[1].weight), cl)
        self.cd3 = _p(_mm(tfr.conv_dec3.weight, tfr.up_dec2[1].up[1].weight, tfr.up_dec2[0].up[1].weight), cl)
        self.wr, self.br = _p(recons.weight.flip(0), cl), _p(recons.bias.flip(0), cl)

    def forward(self, feat, x, ef, eb, df, db):
        e = [a + b for a, b in zip(ef, eb)]
        d = [a + b for a, b in zip(df, db)]
        t = self.orb1(feat)
        t = t + F.conv2d(e[0], self.ce1) + F.conv2d(d[0], self.cd1)
        t = self.orb2(t)
        t = t + up2(F.conv2d(e[1], self.ce2) + F.conv2d(d[1], self.cd2))
        t = self.orb3(t)
        t = t + up2(up2(F.conv2d(e[2], self.ce3) + F.conv2d(d[2], self.cd3)))
        return x + F.conv2d(t, self.wr, self.br, padding=2).float()


class Fast(nn.Module):
    """The float16 parts of dbisf-RNN-MBP: frame (FFrame: shallow + the two first encoder levels), fwd, bwd (FCell),
    head (FHead)."""

    def __init__(self, net, cl=True):
        super().__init__()
        self.shallow = FShallow(net.shallow_cell, cl)
        self.fwd = FCell(net.forward_encoder, net.forward_decoder, cl)
        self.bwd = FCell(net.backward_encoder, net.backward_decoder, cl)
        self.head = FHead(net.TFR, net.recons, cl)
        self.frame = FFrame(self.shallow, self.fwd, self.bwd)
