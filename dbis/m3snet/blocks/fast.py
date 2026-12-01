"""The inference path of dbisf-M3SNet* (M3SNet(fast=True)): the network of dbis with the same weights, computed on
channels-last token maps [B, H, W, C] with fewer and cheaper kernels.

- 1x1 convs are matrix products over the last dim (F.linear), so that torch.compile (max-autotune) fuses the bias,
  the gates and the residual adds into the product kernels; LayerNorm over the last dim with float32 statistics (its
  scale and shift are already folded into the next conv by dbis).
- The depthwise 3x3 convs: cudnn's NHWC depthwise kernel on the channels-last view (2-3x faster than nine shifted
  sums fused by inductor; those remain behind env M3S_DWSUM=1).
- The down convs (2x2, stride 2), the first and last 3x3 conv: cudnn on the channels-last view. PixelShuffle as a
  reshape of the token map.
- TLC (rows *_TLC): the fast window mean of dbisf-NAFNet-64 (nafnet/blocks/nafblock.py, cell()): the window mean and
  the attention's 1x1 conv on the map pooled into cells, then bilinear upsampling; cell means and window sums in
  float32, the 1x1 conv and the upsampling in the compute precision.
- The bottleneck attention: q k^T and its softmax in float32 (c x c per head), the rest in the compute precision, its
  qkv weights / 16 and project_out * 16 in float16 (q, k are normalised, v is linear: exact).
- Weights: float16 copies made once after loading (non-persistent buffers h_<name> of every conv), so the forward
  casts nothing; the state dict stays the one of dbis. Autocast is switched off inside: the precision is explicit.
- float16 range: M3SNet-32 overflows float16 (the authors' code too, so the benchmark ran it in float32). The float16
  copies carry power-of-2 scales (prepare(), net.scales, calibrated on frames of every test set) that keep the
  residual stream and the gates of the large blocks under 2048; exact algebra, no change in float32.
- The final residual is added to the float32 input.
"""
import os

import torch
import torch.nn.functional as F

DW_SUM = os.environ.get("M3S_DWSUM") == "1"
ATTN_SCALE = 16.0

from ...nafnet.blocks.nafblock import cell, window_mean


@torch.no_grad()
def prepare(net):
    """float16 copies of every parameter as non-persistent buffers h_<name> of its module (made after load), with the
    float16 range scales of net.scales folded in (exact algebra, powers of 2; the float32 path keeps the weights):
    stream_scale S: the residual stream (and everything linear in it: skips, fusion, up/down, the attention) is carried
    divided by S: intro weight and bias, down biases, conv3 and conv5 of every block / S, ending weight * S; the
    LayerNorms are scale invariant (their eps / S^2). block_scales {block: [a, c]}: conv1 (and the depthwise bias) / a,
    so the gate is / a^2, undone in sca and conv3 (* a^2); conv4 / c, the second gate / c^2, undone in conv5 (* c^2)."""
    sc = getattr(net, "scales", None) or {}
    S = float(sc.get("stream_scale", 1))
    mult = {}

    def f(mod, pname, v):
        mult[(id(mod), pname)] = mult.get((id(mod), pname), 1.0) * v

    blocks = [m for m in net.modules() if hasattr(m, "conv5") and hasattr(m, "sca")]
    if S != 1:
        f(net.intro, "weight", 1 / S)
        f(net.intro, "bias", 1 / S)
        for d in net.downs:
            f(d, "bias", 1 / S)
        f(net.ending, "weight", S)
        for m in blocks:
            for conv in (m.conv3, m.conv5):
                f(conv, "weight", 1 / S)
                f(conv, "bias", 1 / S)
    for m in blocks:
        m.eps16 = 1e-6 / S ** 2
    for m in net.modules():
        if hasattr(m, "qkv") and hasattr(m, "project_out"):
            f(m.qkv, "weight", 1 / ATTN_SCALE)
            f(m.project_out, "weight", ATTN_SCALE)
    for name, (a, c) in sc.get("block_scales", {}).items():
        m = net.get_submodule(name)
        f(m.conv1, "weight", 1 / a)
        f(m.conv1, "bias", 1 / a)
        f(m.conv2, "bias", 1 / a)
        f(m.sca, "weight", a * a)
        f(m.conv3, "weight", a * a)
        f(m.conv4, "weight", 1 / c)
        f(m.conv4, "bias", 1 / c)
        f(m.conv5, "weight", c * c)
    for m in net.modules():
        for pname, p in list(m.named_parameters(recurse=False)):
            if p.device.type == "meta":
                return
            h = (p.detach().float() * mult.get((id(m), pname), 1.0)).half().contiguous()
            m.register_buffer("h_" + pname, h, persistent=False)


def W(m, name, dt):
    return getattr(m, name) if dt == torch.float32 else getattr(m, "h_" + name)


def lin(conv, x, dt):
    b = W(conv, "bias", dt) if conv.bias is not None else None
    return F.linear(x, W(conv, "weight", dt).flatten(1), b)


def conv_cl(conv, x, dt, **kw):
    """cudnn conv of an NHWC token map through its channels-last NCHW view."""
    b = W(conv, "bias", dt) if conv.bias is not None else None
    w = W(conv, "weight", dt).contiguous(memory_format=torch.channels_last)
    y = F.conv2d(x.permute(0, 3, 1, 2), w, b, conv.stride, conv.padding, 1, conv.groups)
    return y.permute(0, 2, 3, 1)


def dw3(x, w, b):
    """depthwise 3x3 (padding 1) of NHWC x with weight [C, 1, 3, 3] and bias [C] (or None)."""
    if DW_SUM and torch.compiler.is_compiling():
        h, wd = x.shape[1:3]
        xp = F.pad(x, (0, 0, 1, 1, 1, 1))
        k = w[:, 0].permute(1, 2, 0)
        y = None
        for i in range(3):
            for j in range(3):
                t = xp[:, i:i + h, j:j + wd] * k[i, j]
                y = t if y is None else y + t
        return y if b is None else y + b
    y = F.conv2d(x.permute(0, 3, 1, 2), w.contiguous(memory_format=torch.channels_last), b, 1, 1, 1, x.shape[-1])
    return y.permute(0, 2, 3, 1)


def ln(x, eps=1e-6):
    xf = x.float()
    mu = xf.mean(-1, keepdim=True)
    var = (xf - mu).pow(2).mean(-1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + eps)).to(x.dtype)


def sca(m, x, dt):
    """The simplified channel attention of a NAFBlock on NHWC x: [B, 1, 1, C] (global) or [B, H, W, C] (TLC)."""
    h, w = x.shape[1:3]
    if m.k is None or (m.k >= h and m.k >= w):
        return lin(m.sca, x.float().mean((1, 2), keepdim=True).to(dt), dt)
    r = cell(m.k, h, w) if m.fast else 1
    if r == 1:
        wt, bs = W(m.sca, "weight", dt).float(), W(m.sca, "bias", dt).float()
        return F.conv2d(window_mean(x.permute(0, 3, 1, 2).float(), m.k), wt, bs).permute(0, 2, 3, 1).to(dt)
    b, _, _, c = x.shape
    p = x.view(b, h // r, r, w // r, r, c).float().mean((2, 4))                      # cell means, NHWC
    p = window_mean(p.permute(0, 3, 1, 2), m.k // r).permute(0, 2, 3, 1)
    a = lin(m.sca, p.to(dt), dt).permute(0, 3, 1, 2)
    return F.interpolate(a, scale_factor=r, mode="bilinear", align_corners=False).permute(0, 2, 3, 1)


def block(m, x, dt):
    """NAFBlock (dbis/nafnet Block m, folded weights) on NHWC x."""
    c = x.shape[-1]
    eps = 1e-6 if dt == torch.float32 else m.eps16
    a = lin(m.conv1, ln(x, eps), dt)
    if DW_SUM:
        w2, b2 = W(m.conv2, "weight", dt), W(m.conv2, "bias", dt)
        g = dw3(a[..., :c], w2[:c], b2[:c]) * dw3(a[..., c:], w2[c:], b2[c:])
    else:
        d = dw3(a, W(m.conv2, "weight", dt), W(m.conv2, "bias", dt))
        g = d[..., :c] * d[..., c:]
    y = x + lin(m.conv3, g * sca(m, g, dt), dt)
    z = lin(m.conv4, ln(y, eps), dt)
    return y + lin(m.conv5, z[..., :c] * z[..., c:], dt)


def seq(blocks, x, dt):
    for m in blocks:
        x = block(m, x, dt)
    return x


def up(mod, x, dt):
    """Sequential(1x1 conv c -> 2c, PixelShuffle(2)) on NHWC x."""
    y = lin(mod[0], x, dt)
    b, h, w, c4 = y.shape
    c = c4 // 4
    return y.view(b, h, w, c, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * w, c)


def attention(m, x, dt):
    """The transposed attention of the bottleneck (blocks/attention.py) on NHWC x. No biases: it is linear in the
    stream scale S; in float16 its qkv weights carry 1 / ATTN_SCALE (undone in project_out)."""
    b, h, w, c = x.shape
    qkv = dw3(lin(m.qkv, x, dt), W(m.qkv_dwconv, "weight", dt), None)
    nh, ch = m.num_heads, c // m.num_heads
    q, k, v = (t.reshape(b, h * w, nh, ch).permute(0, 2, 3, 1) for t in qkv.chunk(3, -1))     # [B, heads, ch, N]
    q = F.normalize(q.float(), dim=-1)
    k = F.normalize(k.float(), dim=-1)
    attn = ((q @ k.transpose(-2, -1)) * m.temperature.float()).softmax(dim=-1)
    o = (attn.to(dt) @ v).permute(0, 3, 1, 2).reshape(b, h, w, c)
    return lin(m.project_out, o, dt)


def forward(net, x):
    """x [B, 3, H, W] float32, already padded to a multiple of net.mult -> float32 output of the same size."""
    dev = x.device.type
    dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
    with torch.autocast(dev, enabled=False):
        x = x.float()
        t = conv_cl(net.intro, x.to(dt).permute(0, 2, 3, 1), dt)
        encs = []
        for enc, down in zip(net.encoders, net.downs):
            t = seq(enc, t, dt)
            encs.append(t)
            t = conv_cl(down, t, dt)
        for a in net.middle_blks:
            t = attention(a, t, dt)
        n = len(encs)
        fuse = [seq(net.middle[i], encs[i] + up(net.middle_ups[i], encs[i + 1], dt), dt) for i in range(n - 1)]
        fuse.append(encs[-1])
        for i in range(n - 2):
            fuse[i] = seq(net.middle[i + 3], fuse[i] + up(net.middle_ups[i + 3], fuse[i + 1], dt), dt)
        for u, dec, skip in zip(net.ups, net.decoders, reversed(fuse)):
            t = seq(dec, up(u, t, dt) + skip, dt)
        y = conv_cl(net.ending, t, dt).permute(0, 3, 1, 2).float()
        return y + x
