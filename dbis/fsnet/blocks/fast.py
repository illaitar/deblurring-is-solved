"""The fast path of FSNet (dbisf-FSNet): the same weights as dbis-FSNet, inference only.

What it changes (each the same function up to float rounding):
- The local means AvgPool2d(base_size=80) (Gap, Patch_ap, SFconv) as box sums. BOX = "mm" (dbisf): two matrix
  products with band matrices of 1/k (one row per distinct window, n - k + 1 of them), built once per shape outside
  the compiled graph (prepare), float16 inputs with float32 accumulation and the rounding of 1/k corrected in float32;
  the border rows and columns then repeat the first or last window (index_select), which is the authors' replicate
  padding of the valid output. "cs": the authors' cumulative sums in float32 (torch.compile fails on them in this
  PyTorch, as on the authors' code; eager only). In the authors' eager fp16 code the scans, pads and gathers of these
  means take about 40 % of the time.
- Patch_ap splits the map into 2x2 quadrants (einops '(p1 w1) (p2 w2)'): the means are taken inside each quadrant on a
  view of the map, with no rearranging copies.
- Gap and Patch_ap: x_d * fd + (x - x_d) * (fh + 1) = (fh + 1) * x + (fd - fh - 1) * x_d (per channel).
- dynamic_filter: the filter is one softmax-normalised k x k kernel per group (its input is the global mean), so the
  unfold (k^2 copies of the map) becomes one depthwise conv of the reflect-padded map (DYN = "conv"; k^2 shifted
  products fused by inductor, "shift", were slower: 73 ms against 69). SFconv's local mean is taken of
  low + high = its input.
- The coarse outputs of the decoder (1/4 and 1/2, used only by the training loss) are not computed; the 0.5x nearest
  input pyramid is strided slicing.
- Padding to a multiple of 8 with replicate, as the benchmark ran the authors' code (dbis keeps the authors' reflect).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

TRAIN_SIZE = 256
BOX = os.environ.get("FSNET_BOX", "mm")
RED = os.environ.get("FSNET_RED", "1") == "1"        # products with the distinct windows only, then replicated
DYN = os.environ.get("FSNET_DYN", "conv")   # dynamic filter: "shift" (k*k shifted products, fused when compiled),
#                                             "conv" (depthwise conv), "auto" (shift when compiled, else conv)
_MATS = {}


def _kern(n, base=80):
    return max(1, min(n, n * base // TRAIN_SIZE))


def _band(n, k, device, dtype):
    """The local mean along one axis of length n, kernel k, as the authors (valid windows, then the output replicate-
    padded): (M [nout, n] with M[s, j] = 1/k for j in window s, idx [n] = the window of every output position, the
    float32 correction c = (1/k) / dtype(1/k)). RED = False: M already expanded to [n, n] and idx None."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = (n, k, device, dtype, RED)
    if key not in _MATS:
        nout = n - k + 1
        lo = (n - nout) // 2
        idx = (torch.arange(n, device=device) - lo).clamp(0, nout - 1)
        s = torch.arange(nout, device=device) if RED else idx
        j = torch.arange(n, device=device)
        m = ((j[None] >= s[:, None]) & (j[None] < s[:, None] + k)).to(dtype) * (1.0 / k)
        c = (1.0 / k) / float((np.float16 if dtype == torch.float16 else np.float32)(1.0 / k))
        _MATS[key] = (m, idx if RED else None, c)
    return _MATS[key]


def prepare(h, w, device):
    """Build the band matrices of a padded frame size h x w (multiples of 8) before a compiled call, so that the
    compiled graph reads them as constants."""
    for s in range(4):
        for n in (h >> s, w >> s):
            for dt in (torch.float16, torch.float32):
                _band(n, _kern(n), torch.device(device), dt)


def _expand(y, ih, iw, dh, dw):
    """Replicate the border windows: y[..., ih, ...][..., iw] on dims dh, dw (None = already full)."""
    if ih is not None:
        y = y.index_select(dh, ih)
    if iw is not None:
        y = y.index_select(dw, iw)
    return y


def box_mm(x, h, w, kh, kw):
    """Local mean over the last two dims (h, w) of x [..., h, w] with kernel (kh, kw), replicate-padded output."""
    dt = torch.float16 if x.dtype in (torch.float16, torch.bfloat16) else torch.float32
    mh, ih, ch = _band(h, kh, x.device, dt)
    mw, iw, cw = _band(w, kw, x.device, dt)
    y = torch.matmul(x.to(dt), mw.t())
    y = torch.matmul(mh, y)
    return _expand(y, ih, iw, -2, -1), ch * cw


def box_cs(x, h, w, kh, kw):
    s = F.pad(x.float().cumsum(-1), (1, 0))
    d = s[..., kw:] - s[..., :-kw]
    s = F.pad(d.cumsum(-2), (0, 0, 1, 0))
    d = (s[..., kh:, :] - s[..., :-kh, :]) / (kh * kw)
    _h, _w = d.shape[-2:]
    lead = d.shape[:-2]
    d = d.reshape(-1, 1, _h, _w)
    d = F.pad(d, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")
    return d.reshape(*lead, h, w), 1.0


def box(x, h, w, kh, kw):
    return (box_mm if BOX == "mm" else box_cs)(x, h, w, kh, kw)


def gap(m, x):
    """Gap: (fh + 1) x + (fd - fh - 1) mean(x)."""
    n, c, h, w = x.shape
    b, corr = box(x, h, w, _kern(h), _kern(w))
    a = (m.fscale_h + 1.0)[None, :, None, None]
    bb = ((m.fscale_d - m.fscale_h - 1.0) * corr)[None, :, None, None]
    return (a * x.float() + bb * b.float()).to(x.dtype)


def patch_ap(m, x):
    """Patch_ap (p = 2): per quadrant and channel, h x + (l - h) mean_quadrant(x)."""
    n, c, H, W = x.shape
    p = m.patch_size
    h, w = H // p, W // p
    kh, kw = _kern(h), _kern(w)
    q = x.view(n, c, p, h, p, w)                          # quadrant (p1, p2) = q[:, :, p1, :, p2, :] (a view)
    if BOX == "mm":
        dt = torch.float16 if x.dtype in (torch.float16, torch.bfloat16) else torch.float32
        mh, ih, ch = _band(h, kh, x.device, dt)
        mw, iw, cw = _band(w, kw, x.device, dt)
        b = torch.matmul(q.to(dt), mw.t())                                   # along w
        nh, nw = mh.shape[0], mw.shape[0]
        b = torch.matmul(mh, b.reshape(n, c, p, h, p * nw)).view(n, c, p, nh, p, nw)   # along h
        b = _expand(b, ih, iw, 3, 5)
        corr = ch * cw
    else:
        b, corr = box_cs(q.transpose(3, 4), h, w, kh, kw)
        b = b.transpose(3, 4)
    hh = m.h.view(c, p, p)[None, :, :, None, :, None]
    ll = ((m.l.view(c, p, p) - m.h.view(c, p, p)) * corr)[None, :, :, None, :, None]
    out = hh * q.float() + ll * b.float()
    return out.reshape(n, c, H, W).to(x.dtype)


def sfconv(m, low, x):
    """SFconv(low, x - low): out(high * ha + low * la) with ha, la from fc(mean(x))."""
    n, c, h, w = x.shape
    b, corr = box(x, h, w, _kern(h), _kern(w))
    z = F.conv2d(b, m.fc.weight * corr, m.fc.bias)
    att = torch.softmax(torch.cat([F.conv2d(z, m.fcs[0].weight, m.fcs[0].bias),
                                   F.conv2d(z, m.fcs[1].weight, m.fcs[1].bias)], dim=1).float(), dim=1)
    ha, la = att.to(x.dtype).chunk(2, dim=1)
    return m.out((x - low) * ha + low * la)


def dyn_filter(m, x):
    n, c, h, w = x.shape
    k = m.kernel_size
    g = m.group
    f = m.bn(m.conv(x.mean(dim=(2, 3), keepdim=True)))       # [n, g*k*k, 1, 1]
    f = torch.softmax(f.float().view(n, g, k * k), dim=-1)     # over the taps
    xp = F.pad(x, (k // 2,) * 4, mode="reflect")
    if DYN == "shift" or (DYN == "auto" and torch.compiler.is_compiling()):
        wc = f[:, :, None, :].expand(n, g, c // g, k * k).reshape(n, c, k * k)
        low = 0
        for t in range(k * k):
            a, b = divmod(t, k)
            low = low + wc[:, :, t, None, None] * xp[:, :, a:a + h, b:b + w].float()
        low = low.to(x.dtype)
    else:
        wgt = f[:, :, None, :].expand(n, g, c // g, k * k).reshape(n * c, 1, k, k).to(x.dtype)
        low = F.conv2d(xp.reshape(1, n * c, h + k - 1, w + k - 1), wgt, groups=n * c).view(n, c, h, w)
    return sfconv(m.modulate, low, x)


def resblock(m, x):
    out = m.conv1(x)
    if m.filter:
        k3, k5 = out.chunk(2, dim=1)
        out = torch.cat((dyn_filter(m.dyna, k3), dyn_filter(m.dyna_2, k5)), dim=1)
    nl, loc = out.chunk(2, dim=1)
    out = torch.cat((gap(m.global_ap, nl), patch_ap(m.localap, loc)), dim=1)
    return m.conv2(out) + x


def chain(stage, x):
    for layer in stage.layers:
        x = resblock(layer, x)
    return x


def unet(stage, x):
    u = stage.layers
    res = x
    for i, layer in enumerate(u.layers):
        if i == u.num_res // 4:
            skip = x
            x = u.down(x)
        if i == u.num_res - u.num_res // 4:
            x = F.interpolate(x, res.shape[2:], mode="bilinear", align_corners=False)
            x = u.conv(torch.cat((x, skip), dim=1))
        x = resblock(layer, x)
    return x + res


def forward(net, x):
    """x [B, 3, H, W], H and W multiples of 8 -> the full-scale output."""
    if not torch.compiler.is_compiling():
        prepare(x.shape[-2], x.shape[-1], x.device)
    x_2 = x[..., ::2, ::2]
    x_4 = x_2[..., ::2, ::2]
    z2 = net.SCM2(x_2)
    z4 = net.SCM1(x_4)
    fe = net.feat_extract
    res1 = unet(net.Encoder[0], fe[0](x))
    res2 = chain(net.Encoder[1], net.FAM2(fe[1](res1), z2))
    z = chain(net.Encoder[2], net.FAM1(fe[2](res2), z4))
    z = chain(net.Decoder[0], z)
    z = net.Convs[0](torch.cat([fe[3](z), res2], dim=1))
    z = chain(net.Decoder[1], z)
    z = net.Convs[1](torch.cat([fe[4](z), res1], dim=1))
    z = fe[5](unet(net.Decoder[2], z))
    return z + x
