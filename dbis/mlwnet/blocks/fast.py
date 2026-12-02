"""The inference path of dbisf-MLWNet* (MLWNet(fast=True)): the network of dbis with the same weights and state dict,
computed on channels-last token maps [B, H, W, C] with fewer and cheaper kernels.

- Folding (exact algebra, float64, done once after load_state_dict into non-persistent buffers): the LayerNorm scale
  and shift into the next 1x1 conv, beta into conv3 and gamma into conv5 of every block.
- The learnable wavelet block (LWN): the DWT (four 2x2 stride-2 filters per channel) followed by the 1x1 conv
  4c -> 6c is one 2x2 stride-2 conv c -> 6c, computed as a space-to-depth reshape and one matrix product (the
  LayerNorm affine folded in as well); the 1x1 conv 6c -> 4c followed by the inverse DWT (a stride-2 transposed conv
  with 2x2 filters per channel) is one 1x1 conv 6c -> 4c and a pixel shuffle. Exact because the maps are even (the
  input is padded to 16) so the DWT pads nothing.
- 1x1 convs as matrix products over the last dim (F.linear), so that torch.compile fuses LayerNorm, biases, gates,
  GELU, the channel-attention product and the residual adds into neighbouring kernels; LayerNorm statistics in
  float32. Depthwise 3x3 / 7x7 convs and the 2x2 / 3x3 dense convs: cudnn on the channels-last NCHW view.
- TLC rows: the window mean of the authors' windows as two float16 matrix products with band matrices (entries
  2^-p, exact; float32 accumulation, the factor 2^p / k folded into the attention's 1x1 conv), built once per call;
  the 1x1 conv in float16 (the float32 path keeps the integral image of dbis); the cell-map window of dbisf-NAFNet-64
  (MLWNet(tlc_cell=True)) moves this network by up to 0.2 dB per set (its TLC outputs are unstable), so it is off.
- float16: the weight copies are float16 (h_ buffers), with an optional power-of-2 stream scale S (net.scales
  {"stream_scale": S}): the residual stream is carried / S, LayerNorm eps / S^2; the channel attention / A
  and conv3 * A (A keeps gate * attention under the float16 range); exact algebra. Autocast is switched
  off inside; the precision is explicit (float16 when restore() runs under autocast).
- The final residual is added to the float32 input.
"""
import torch
import torch.nn.functional as F

from ...nafnet.blocks.nafblock import cell, window_mean
from .wavelet import filt2d

STATS = None            # dict: name -> largest |value| (calibration, eager float32 only)


def _stat(name, t):
    if STATS is not None:
        v = t.detach().abs().max().item()
        STATS[name] = max(STATS.get(name, 0.0), v)


def _put(mod, key, t, scale=1.0):
    mod.register_buffer("f_" + key, t.float().contiguous(), persistent=False)
    mod.register_buffer("h_" + key, (t * scale).half().contiguous(), persistent=False)


def _ln_fold(w, b, g, bt):
    """1x1 conv (w [o, i], b [o]) after a LayerNorm with scale g and shift bt -> folded (w, b)."""
    return w * g[None, :], b + w @ bt


@torch.no_grad()
def prepare(net):
    """Folded float32 (f_<key>) and float16 (h_<key>) copies of the weights the fast path uses, as non-persistent
    buffers of their modules (made after load_state_dict; the state dict stays the one of dbis)."""
    for p in net.parameters():
        if p.device.type == "meta":
            return
    sc = getattr(net, "scales", None) or {}
    S = float(sc.get("stream_scale", 1))
    A = float(sc.get("sca_scale", 1))
    d = lambda t: t.detach().double()

    def plain(conv, bias_scale=1.0, w_scale=1.0):
        _put(conv, "w", d(conv.weight), w_scale)
        if conv.bias is not None:
            _put(conv, "b", d(conv.bias), bias_scale)

    plain(net.encoder.feature_embed, 1 / S, 1 / S)
    for k in (1, 2, 3):
        plain(getattr(net.encoder, f"down{k}"), 1 / S)
    for up in (net.fusion.up43, net.fusion.up32, net.decoder.up43, net.decoder.up32, net.decoder.up21):
        plain(up[0])
    plain(net.decoder.head1.block[0], 1.0, S)
    _put(net.decoder, "alpha", d(net.decoder.alpha).flatten())

    for m in net.modules():
        name = type(m).__name__
        if name not in ("NAFBlock", "WaveletBlock"):
            continue
        m.eps16, m.inv_a, m.cell = 1e-6 / S ** 2, 1 / A, bool(getattr(net, "tlc_cell", False))
        m.k = m.sca[0].k
        c = m.conv3.weight.shape[0]
        g1, bt1 = d(m.norm1.weight), d(m.norm1.bias)
        g2, bt2 = d(m.norm2.weight), d(m.norm2.bias)
        beta, gamma = d(m.beta).flatten(), d(m.gamma).flatten()
        if name == "NAFBlock":
            w1, b1 = _ln_fold(d(m.conv1.weight).flatten(1), d(m.conv1.bias), g1, bt1)
            _put(m, "c1w", w1)
            _put(m, "c1b", b1)
            _put(m, "dww", d(m.conv2.weight))
            _put(m, "dwb", d(m.conv2.bias))
        else:
            lw = m.wavelet_block1
            fdec = filt2d(d(lw.dec_lo), d(lw.dec_hi))                       # [4, 2, 2]  (s, u, v)
            frec = filt2d(d(lw.rec_lo), d(lw.rec_hi))
            assert fdec.shape[-1] == 2 and frec.shape[-1] == 2, "fast path assumes 2-tap wavelets"
            w1 = d(lw.conv1.weight).flatten(1).view(6 * c, 4, c)              # [o, s, i]
            wd = torch.einsum("osi,suv->oiuv", w1, fdec)                    # 2x2 stride-2 conv c -> 6c
            bd = d(lw.conv1.bias) + torch.einsum("oiuv,i->o", wd, bt1)
            wd = wd * g1[None, :, None, None]
            _put(m, "dnw", wd.permute(0, 2, 3, 1).reshape(6 * c, 4 * c))   # input order (u, v, i)
            _put(m, "dnb", bd)
            _put(m, "dww", d(lw.conv2.weight))
            _put(m, "dwb", d(lw.conv2.bias))
            w3 = d(lw.conv3.weight).flatten(1).view(4, c, 6 * c)              # [s, i, j]
            _put(m, "upw", torch.einsum("suv,sij->iuvj", frec, w3).reshape(4 * c, 6 * c))   # out order (i, u, v)
            _put(m, "upb", torch.einsum("suv,si->iuv", frec, d(lw.conv3.bias).view(4, c)).reshape(4 * c))
        _put(m, "sw", d(m.sca[1].weight).flatten(1), 1 / A)
        _put(m, "sb", d(m.sca[1].bias), 1 / A)
        _put(m, "c3w", d(m.conv3.weight).flatten(1) * beta[:, None], A / S)
        _put(m, "c3b", d(m.conv3.bias) * beta, 1 / S)
        w4, b4 = _ln_fold(d(m.conv4.weight).flatten(1), d(m.conv4.bias), g2, bt2)
        _put(m, "c4w", w4)
        _put(m, "c4b", b4)
        _put(m, "c5w", d(m.conv5.weight).flatten(1) * gamma[:, None], 1 / S)
        _put(m, "c5b", d(m.conv5.bias) * gamma, 1 / S)


def W(m, key, dt):
    return getattr(m, ("f_" if dt == torch.float32 else "h_") + key)


def lin(m, key, x, dt):
    return F.linear(x, W(m, key + "w", dt), W(m, key + "b", dt))


def conv_cl(conv, x, dt):
    """cudnn conv of an NHWC token map through its channels-last NCHW view."""
    b = W(conv, "b", dt) if conv.bias is not None else None
    w = W(conv, "w", dt).contiguous(memory_format=torch.channels_last)
    y = F.conv2d(x.permute(0, 3, 1, 2), w, b, conv.stride, conv.padding, 1, conv.groups)
    return y.permute(0, 2, 3, 1)


def dw(x, w, b):
    """depthwise k x k conv (padding k // 2) of NHWC x."""
    k = w.shape[-1]
    y = F.conv2d(x.permute(0, 3, 1, 2), w.contiguous(memory_format=torch.channels_last), b, 1, k // 2, 1, x.shape[-1])
    return y.permute(0, 2, 3, 1)


def ln(x, eps):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + eps)).to(x.dtype)


def box(ctx, n, k, x):
    """[n, n] float16 matrix of the TLC window along one axis (row i: the window of output i, start clamped as the
    authors' replicate padding of the valid part), entries 2^-p (exact in float16), and the float32 factor 2^p / k."""
    key = (n, k)
    if key not in ctx:
        kk = min(n, k)
        p = (kk - 1).bit_length()
        st = (torch.arange(n, device=x.device) - (kk - 1) // 2).clamp(0, n - kk)
        j = torch.arange(n, device=x.device)
        m = ((j[None, :] >= st[:, None]) & (j[None, :] < st[:, None] + kk)).to(torch.float16) * 2.0 ** -p
        ctx[key] = (m, 2.0 ** p / kk)
    return ctx[key]


def window_mean_mm(x, k, ctx):
    """The TLC window mean of NHWC float16 x as two matrix products with 0 / 2^-p band matrices (float32
    accumulation); the same windows as the authors' integral image."""
    b, h, w, c = x.shape
    mh, fh = box(ctx, h, k, x)
    mw, fw = box(ctx, w, k, x)
    t = torch.matmul(mh, x.reshape(b, h, w * c)).view(b * h, w, c)
    return torch.matmul(mw, t).view(b, h, w, c), fh * fw


def sca(m, x, dt, ctx=None):
    """The simplified channel attention on NHWC x: [B, 1, 1, C] (global) or [B, H, W, C] (TLC window)."""
    h, w = x.shape[1:3]
    k = m.k
    if k is None or (k >= h and k >= w):
        return F.linear(x.float().mean((1, 2), keepdim=True).to(dt), W(m, "sw", dt), W(m, "sb", dt))
    r = cell(k, h, w) if m.cell else 1
    if r == 1 and dt != torch.float32 and ctx is not None:
        a, f = window_mean_mm(x, k, ctx)
        return F.linear(a, W(m, "sw", dt) * f, W(m, "sb", dt))
    if r == 1:
        a = window_mean(x.permute(0, 3, 1, 2).float(), k).permute(0, 2, 3, 1)
        a = F.linear(a, W(m, "sw", torch.float32), W(m, "sb", torch.float32))
        return (a if dt == torch.float32 else a * m.inv_a).to(dt)
    b, _, _, c = x.shape
    p = x.view(b, h // r, r, w // r, r, c).float().mean((2, 4))
    p = window_mean(p.permute(0, 3, 1, 2), k // r).permute(0, 2, 3, 1)
    a = F.linear(p.to(dt), W(m, "sw", dt), W(m, "sb", dt)).permute(0, 3, 1, 2)
    return F.interpolate(a, scale_factor=r, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


def ffn(m, y, dt, eps):
    c = y.shape[-1]
    z = lin(m, "c4", ln(y, eps), dt)
    _stat("gate2", z)
    return y + F.linear(z[..., :c] * z[..., c:], W(m, "c5w", dt), W(m, "c5b", dt))


def nafblock(m, x, dt, ctx=None):
    c = x.shape[-1]
    eps = 1e-6 if dt == torch.float32 else m.eps16
    t = dw(F.linear(ln(x, eps), W(m, "c1w", dt), W(m, "c1b", dt)), W(m, "dww", dt), W(m, "dwb", dt))
    _stat("gate1", t)
    g = t[..., :c] * t[..., c:]
    a = sca(m, g, dt, ctx)
    _stat("sca", a)
    _stat("gsca", g.float() * a.float())
    y = x + F.linear(g * a, W(m, "c3w", dt), W(m, "c3b", dt))
    out = ffn(m, y, dt, eps)
    _stat("stream", out)
    return out


def waveletblock(m, x, dt, ctx=None):
    b, h, w, c = x.shape
    eps = 1e-6 if dt == torch.float32 else m.eps16
    n = ln(x, eps).view(b, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h // 2, w // 2, 4 * c)
    t = F.linear(n, W(m, "dnw", dt), W(m, "dnb", dt))
    t = F.gelu(dw(t, W(m, "dww", dt), W(m, "dwb", dt)))
    _stat("lwn", t)
    t = F.linear(t, W(m, "upw", dt), W(m, "upb", dt))
    t = t.view(b, h // 2, w // 2, c, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, h, w, c)
    _stat("lwn_out", t)
    a = sca(m, t, dt, ctx)
    _stat("sca", a)
    _stat("gsca", t.float() * a.float())
    y = x + F.linear(t * a, W(m, "c3w", dt), W(m, "c3b", dt))
    out = ffn(m, y, dt, eps)
    _stat("stream", out)
    return out


def seq(blocks, x, dt, ctx=None):
    for m in blocks:
        x = (nafblock if type(m).__name__ == "NAFBlock" else waveletblock)(m, x, dt, ctx)
    return x


def up(mod, x, dt):
    """Sequential(1x1 conv c -> 2c without bias, PixelShuffle(2)) on NHWC x."""
    y = F.linear(x, W(mod[0], "w", dt).flatten(1))
    b, h, w, c4 = y.shape
    c = c4 // 4
    return y.view(b, h, w, c, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * w, c)


def forward(net, x):
    """x [B, 3, H, W] float32, already padded to a multiple of 16 -> float32 output of the same size."""
    dev = x.device.type
    dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
    with torch.autocast(dev, enabled=False):
        x = x.float()
        ctx = {}
        e, f, dc = net.encoder, net.fusion, net.decoder
        x1 = seq(e.b1, conv_cl(e.feature_embed, x.to(dt).permute(0, 2, 3, 1), dt), dt, ctx)
        x2 = seq(e.b2, conv_cl(e.down1, x1, dt), dt, ctx)
        x3 = seq(e.b3, conv_cl(e.down2, x2, dt), dt, ctx)
        x4 = seq(e.b4, conv_cl(e.down3, x3, dt), dt, ctx)
        x3 = seq(f.d3, up(f.up43, x4, dt) + x3, dt, ctx)
        x2n = seq(f.d2, up(f.up32, x3, dt) + x2, dt, ctx)
        t = seq(dc.d4, x4, dt, ctx)
        t = seq(dc.d3, up(dc.up43, t, dt) + x3, dt, ctx)
        t = seq(dc.d2, up(dc.up32, t, dt) + x2n, dt, ctx)
        t = seq(dc.d1, up(dc.up21, t + x2n * W(dc, "alpha", dt), dt) + x1, dt, ctx)
        y = conv_cl(dc.head1.block[0], t, dt).permute(0, 3, 1, 2).float()
        return y + x
