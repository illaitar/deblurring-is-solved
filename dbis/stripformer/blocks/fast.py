"""dbisf: the fast path of Stripformer (net.py, fast=True). Inference only; the state dict is the dbis one, and the
tensors used here are derived from it once after load_state_dict (prepare(), non-persistent buffers in float32 and
float16), so dbis and dbisf load the same weight file.

What differs from the dbis forward (the same function up to float rounding):
- the strip blocks run on token maps [B, H, W, C] (channels last) end to end, no view/permute round trips;
- LayerNorm scale and shift folded into the next linear map (attention_norm -> conv_input, ffn_norm -> fc1);
- conv_input and the q/k/v projections of both halves (Intra: qkv_local_h / qkv_local_v, Inter: conv_h / conv_v)
  merged into one C -> 3C matrix (both linear);
- intra-strip attention (32-dim heads over rows and columns) by scaled_dot_product_attention (flash), the inter-strip
  attention (one token per row / column, heads of W*d or H*d features) as two batched products with a float32 softmax;
- the convolutional head and tail in channels_last on float16 copies of the weights (no autocast casts), the 1x1 convs
  as matrix products on the token layout.
"""
import math
import os

import torch
import torch.nn.functional as F

_SUF = {torch.float16: "h", torch.float32: "s"}
# switches (env, for trials): STRIP_PEG=shift (default: PEG's depthwise 3x3 as nine shifted sums when compiled, which
# inductor fuses with the residual and the next LayerNorm; cuDNN in eager mode, where the sums are slower) or conv
# (cuDNN always: it converts channels_last to NCHW and back, 7.4 ms per frame of copies); STRIP_PAD8=1 (default: stem
# conv on 8 input channels, output conv on 8 output channels, zero weights, exact)
PEG = os.environ.get("STRIP_PEG", "shift")
PAD8 = os.environ.get("STRIP_PAD8", "1") == "1"


def _put(m, name, t):
    """Register t (float32) as two non-persistent buffers of m: float16 and float32."""
    for dt, s in _SUF.items():
        v = t.to(dt)
        if v.dim() == 4:
            v = v.contiguous(memory_format=torch.channels_last)
        else:
            v = v.contiguous()
        m.register_buffer(f"_f_{name}_{s}", v, persistent=False)


def _get(m, name, dt):
    return getattr(m, f"_f_{name}_{_SUF[dt]}")


def _mat(w):
    return w.double().reshape(w.shape[0], -1)


@torch.no_grad()
def prepare_block(m, inter):
    """Intra_SA / Inter_SA -> folded matrices: in_w [3C, C] (LN1 + conv_input + q/k/v of both halves), fo, fc1 (with LN2),
    fc2, peg."""
    c = m.attention_norm.normalized_shape[0]
    h2 = c // 2
    g, b = m.attention_norm.weight.double(), m.attention_norm.bias.double()
    wi, bi = _mat(m.conv_input.weight), m.conv_input.bias.double()
    wi, bi = wi * g[None], wi @ b + bi                                     # LayerNorm affine folded
    ph, pv = (m.conv_h, m.conv_v) if inter else (m.qkv_local_h, m.qkv_local_v)
    rows = []
    for p, sl in ((ph, slice(0, h2)), (pv, slice(h2, c))):
        wp, bp = _mat(p.weight), p.bias.double()
        rows.append((wp @ wi[sl], wp @ bi[sl] + bp))
    _put(m, "in_w", torch.cat([r[0] for r in rows]).float())
    _put(m, "in_b", torch.cat([r[1] for r in rows]).float())
    _put(m, "fo_w", _mat(m.fuse_out.weight).float())
    _put(m, "fo_b", m.fuse_out.bias.float())
    g2, b2 = m.ffn_norm.weight.double(), m.ffn_norm.bias.double()
    w1, bb1 = m.ffn.fc1.weight.double(), m.ffn.fc1.bias.double()
    _put(m, "f1_w", (w1 * g2[None]).float())
    _put(m, "f1_b", (w1 @ b2 + bb1).float())
    _put(m, "f2_w", m.ffn.fc2.weight.float())
    _put(m, "f2_b", m.ffn.fc2.bias.float())
    _put(m, "peg_w", m.PEG.PEG.weight.float())
    _put(m, "peg_b", m.PEG.PEG.bias.float())
    m._fast_eps = (m.attention_norm.eps, m.ffn_norm.eps)


@torch.no_grad()
def prepare_conv(m):
    """A Conv2d / ConvTranspose2d / Linear-like 1x1 conv: float16 and float32 copies of weight and bias; the 3-channel
    convs (stem input, output) also zero-padded to 8 channels."""
    _put(m, "w", m.weight.float())
    _put(m, "b", m.bias.float())
    if isinstance(m, torch.nn.Conv2d) and m.in_channels == 3:
        _put(m, "w8", F.pad(m.weight.float(), (0, 0, 0, 0, 0, 5)))
    if isinstance(m, torch.nn.Conv2d) and m.out_channels == 3:
        _put(m, "w8", F.pad(m.weight.float(), (0, 0, 0, 0, 0, 0, 0, 5)))
        _put(m, "b8", F.pad(m.bias.float(), (0, 5)))


def _ln(x, eps):
    """LayerNorm over the last dim without affine (folded into the next matrix); statistics in float32."""
    return F.layer_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


def _attn_big(q, k, v, scale):
    """Inter-strip attention: q, k, v [N, L, F] with F = W*d (thousands of features): two products, softmax in float32
    (as autocast runs the authors' softmax)."""
    s = torch.bmm(q, k.transpose(1, 2))
    p = torch.softmax(s.float() * scale, dim=-1).to(q.dtype)
    return torch.bmm(p, v)


def _tail(m, a, dt):
    """LN2 + MLP residual, then PEG (depthwise 3x3 + residual), on [B, H, W, C]."""
    e2 = m._fast_eps[1]
    f = F.linear(F.gelu(F.linear(_ln(a, e2), _get(m, "f1_w", dt), _get(m, "f1_b", dt))),
                 _get(m, "f2_w", dt), _get(m, "f2_b", dt)) + a
    return _dw3(f, _get(m, "peg_w", dt), _get(m, "peg_b", dt)) + f


def _dw3(f, w, b):
    """Depthwise 3x3 conv (padding 1) of tokens f [B, H, W, C], weight [C, 1, 3, 3]."""
    if PEG == "conv" or not torch.compiler.is_compiling():
        return F.conv2d(f.permute(0, 3, 1, 2), w, b, padding=1, groups=f.shape[-1]).permute(0, 2, 3, 1)
    hh, ww = f.shape[1:3]
    fp = F.pad(f, (0, 0, 1, 1, 1, 1))
    acc = b
    for i in range(3):
        for j in range(3):
            acc = acc + fp[:, i:i + hh, j:j + ww, :] * w[:, 0, i, j]
    return acc


def intra(m, x, dt):
    """Intra_SA on tokens x [B, H, W, C]."""
    b, h, w, c = x.shape
    h2, nh = c // 2, m.head_num
    d = h2 // nh
    y = F.linear(_ln(x, m._fast_eps[0]), _get(m, "in_w", dt), _get(m, "in_b", dt))      # [B, H, W, 3C]
    yh, yv = y.split(3 * h2, dim=-1)
    qh = yh.reshape(b * h, w, 3, nh, d).permute(2, 0, 3, 1, 4)                            # [3, BH, nh, W, d]
    oh = F.scaled_dot_product_attention(qh[0], qh[1], qh[2])
    oh = oh.transpose(1, 2).reshape(b, h, w, h2)
    qv = yv.reshape(b, h, w, 3, nh, d).permute(3, 0, 2, 4, 1, 5).reshape(3, b * w, nh, h, d)
    ov = F.scaled_dot_product_attention(qv[0], qv[1], qv[2])                              # [BW, nh, H, d]
    ov = ov.reshape(b, w, nh, h, d).permute(0, 3, 1, 2, 4).reshape(b, h, w, h2)
    a = F.linear(torch.cat([oh, ov], -1), _get(m, "fo_w", dt), _get(m, "fo_b", dt)) + x
    return _tail(m, a, dt)


def inter(m, x, dt):
    """Inter_SA on tokens x [B, H, W, C]: every row (first half of the channels) and every column (second half) is one
    token; head j holds channels j*d..(j+1)*d - 1 of every pixel of the row / column."""
    b, h, w, c = x.shape
    h2, nh = c // 2, m.head_num
    d = h2 // nh
    y = F.linear(_ln(x, m._fast_eps[0]), _get(m, "in_w", dt), _get(m, "in_b", dt)).view(b, h, w, 2, 3, nh, d)
    r = y[:, :, :, 0].permute(3, 0, 4, 1, 2, 5).reshape(3, b * nh, h, w * d)
    oh = _attn_big(r[0], r[1], r[2], 1.0 / math.sqrt(w * d))
    oh = oh.view(b, nh, h, w, d).permute(0, 2, 3, 1, 4).reshape(b, h, w, h2)
    v = y[:, :, :, 1].permute(3, 0, 4, 2, 1, 5).reshape(3, b * nh, w, h * d)
    ov = _attn_big(v[0], v[1], v[2], 1.0 / math.sqrt(h * d))
    ov = ov.view(b, nh, w, h, d).permute(0, 3, 2, 1, 4).reshape(b, h, w, h2)
    a = F.linear(torch.cat([oh, ov], -1), _get(m, "fo_w", dt), _get(m, "fo_b", dt)) + x
    return _tail(m, a, dt)


def block(m, x, dt):
    return inter(m, x, dt) if hasattr(m, "conv_h") else intra(m, x, dt)


def _lrelu(x):
    return F.leaky_relu(x, 0.2)


def conv(m, x, dt):
    """Conv2d m on x [B, C, H, W] (channels_last), float16/float32 copies of its weights."""
    return F.conv2d(x, _get(m, "w", dt), _get(m, "b", dt), m.stride, m.padding)


def convt(m, x, dt):
    return F.conv_transpose2d(x, _get(m, "w", dt), _get(m, "b", dt), m.stride, m.padding)


def lin(m, x, dt):
    """A 1x1 Conv2d m as a matrix product on tokens x [B, H, W, C]."""
    w = _get(m, "w", dt)
    return F.linear(x, w.reshape(w.shape[0], -1), _get(m, "b", dt))


def res(seq, x, dt):
    """_res block (conv, LeakyReLU, conv) + x, then LeakyReLU."""
    return _lrelu(conv(seq[2], _lrelu(conv(seq[0], x, dt)), dt) + x)


def nhwc(x):
    return x.permute(0, 2, 3, 1)


def nchw(t):
    return t.permute(0, 3, 1, 2)


def encoder(e, x, dt):
    """Embeddings: x [B, 3, H, W] (channels_last, dt) -> tokens [B, H/4, W/4, 320], r1, r2 (NCHW channels_last)."""
    s = e.en_layer1_1[0]
    if PAD8:
        x8 = F.pad(x, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=torch.channels_last)
        hx = _lrelu(F.conv2d(x8, _get(s, "w8", dt), _get(s, "b", dt), 1, 1))
    else:
        hx = _lrelu(conv(s, x, dt))
    for s in (e.en_layer1_2, e.en_layer1_3, e.en_layer1_4):
        hx = res(s, hx, dt)
    r1 = hx
    hx = _lrelu(conv(e.en_layer2_1[0], hx, dt))
    for s in (e.en_layer2_2, e.en_layer2_3, e.en_layer2_4):
        hx = res(s, hx, dt)
    return nhwc(_lrelu(conv(e.en_layer3_1[0], hx, dt))), r1, hx


def decoder(d, t, r1, r2, dt):
    """Embeddings_output on tokens t [B, H/4, W/4, 320] -> [B, 3, H, W] (dt, before the global residual)."""
    u = _lrelu(convt(d.de_layer3_1[0], nchw(t), dt))
    t = _lrelu(lin(d.de_layer2_2[0], torch.cat([nhwc(u), nhwc(r2)], -1), dt))
    for i in range(1, 7):
        t = block(getattr(d, f"de_block_{i}"), t, dt)
    hx = _lrelu(convt(d.de_layer2_1[0], nchw(t), dt))
    z = nchw(_lrelu(lin(d.de_layer1_3[0], torch.cat([nhwc(hx), nhwc(r1)], -1), dt)))
    hx = _lrelu(conv(d.de_layer1_3[2], z, dt) + hx)
    hx = res(d.de_layer1_2, hx, dt)
    o = d.de_layer1_1[0]
    if PAD8:
        return _lrelu(F.conv2d(hx, _get(o, "w8", dt), _get(o, "b8", dt), 1, 1)[:, :3])
    return _lrelu(conv(o, hx, dt))


@torch.no_grad()
def prepare(net):
    """Derive the fast tensors of every strip block and of the convs of the head and tail (net.encoder, net.decoder)."""
    from .inter_sa import Inter_SA
    from .intra_sa import Intra_SA
    blocks = [m for m in net.modules() if isinstance(m, (Intra_SA, Inter_SA))]
    inside = {id(c) for blk in blocks for c in blk.modules()}
    for blk in blocks:
        prepare_block(blk, isinstance(blk, Inter_SA))
    for m in list(net.encoder.modules()) + list(net.decoder.modules()):
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)) and id(m) not in inside:
            prepare_conv(m)
