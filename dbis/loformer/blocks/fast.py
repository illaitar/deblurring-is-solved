"""dbisf-LoFormer: the same network as blocks/block.py, run on channels-last token maps [B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare(net) derives, once after loading, the
matrices the fast forward uses (non-persistent buffers in float32 and in the compute dtype):
  * the LayerNorm scale and shift folded into the next 1x1 conv (qkv, project_in): W diag(g) and W b + b' (exact);
  * the hidden width of the FFN padded with zero weights to a multiple of 8 (127 -> 128, 255 -> 256, 510 -> 512,
    1021 -> 1024): aligned matrix products (the padded channels are 0 and drop out);
  * the 1x1 convs as matrices, the depthwise 3x3 weights as [3, 3, C].
The whole-map DCT on [B, H, W, C] is two matrix products with no transposes (along W a batched product over the rows,
along H one product with the [H, W * C] view), in float32 ("mm32", the same products as dbis), TF32 ("tf32"), or by the
real FFT (blocks/fft2.py, "fft2": one 2-D FFT; blocks/fastdct.py, "fft": two 1-D FFTs). The residual stream (and so every DCT, LayerNorm statistics and the residual adds)
stays float32; the 1x1 and depthwise convs, the window attention and its MLP run in the compute dtype (float16 by
default). The window attention is scaled_dot_product_attention with the per-head temperature folded into q.
"""
import math

import torch
import torch.nn.functional as F

from . import fastdct as FD
from . import fft2 as F2
from .dct import dct_matrix

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _ceil8(n):
    return -(-n // 8) * 8


def _set(mod, name, t, dt):
    t = t.detach().contiguous()
    mod.register_buffer(f"_f_{name}", t.to(dt), persistent=False)


def _g(mod, name):
    return getattr(mod, f"_f_{name}")


@torch.no_grad()
def prepare_tb(tb, dt):
    """The fast tensors of one TransformerBlock (dbis/loformer/blocks/block.py) in compute dtype dt."""
    at, ff, n1, n2 = tb.attn[0], tb.ffn[0], tb.norm1.body, tb.norm2.body
    c = at.qkv.weight.shape[1]
    g1, b1 = n1.weight.double(), n1.bias.double()
    w = at.qkv.weight.double()[:, :, 0, 0]                              # [3C, C]
    _set(tb, "wqkv", (w * g1).t(), dt)                                  # [C, 3C]
    _set(tb, "bqkv", w @ b1 + at.qkv.bias.double(), dt)
    _set(tb, "dwq", at.qkv_dwconv.weight.double()[:, 0].permute(1, 2, 0), dt)   # [3, 3, 3C]
    _set(tb, "dwqb", at.qkv_dwconv.bias.double(), dt)
    _set(tb, "wpo", at.project_out.weight.double()[:, :, 0, 0].t(), dt)  # [C, C]
    _set(tb, "bpo", at.project_out.bias.double(), torch.float32)
    _set(tb, "temp", at.temperature.double().view(1, -1, 1, 1), dt)
    _set(tb, "wm", at.mlp[0].weight.double().t(), dt)                   # [64, 64] (in, out)
    _set(tb, "bm", at.mlp[0].bias.double(), dt)
    g2, b2 = n2.weight.double(), n2.bias.double()
    wi = ff.project_in.weight.double()[:, :, 0, 0]                      # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil8(hid)
    bi = wi @ b2 + ff.project_in.bias.double()
    win = wi.new_zeros(2 * hp, c)
    bin_ = wi.new_zeros(2 * hp)
    dw = ff.dwconv.weight.double()[:, 0]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwb = ff.dwconv.bias.double()
    dwbp = dwb.new_zeros(2 * hp)
    for s in (0, 1):
        win[s * hp:s * hp + hid] = (wi * g2)[s * hid:(s + 1) * hid]
        bin_[s * hp:s * hp + hid] = bi[s * hid:(s + 1) * hid]
        dwp[s * hp:s * hp + hid] = dw[s * hid:(s + 1) * hid]
        dwbp[s * hp:s * hp + hid] = dwb[s * hid:(s + 1) * hid]
    _set(tb, "win", win.t(), dt)                                        # [C, 2 hp]
    _set(tb, "bin", bin_, dt)
    _set(tb, "dwf", dwp.permute(1, 2, 0), dt)                           # [3, 3, 2 hp]
    _set(tb, "dwfb", dwbp, dt)
    wo = ff.project_out.weight.double()[:, :, 0, 0]                     # [C, hid]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(tb, "wout", wop.t(), dt)                                       # [hp, C]
    _set(tb, "bout", ff.project_out.bias.double(), torch.float32)
    tb._f_meta = (hp, at.num_heads, at.window_size)


def dwconv(t, w, b):
    """Depthwise 3x3 conv with bias, zero padding, of t [B, H, W, C] with w [3, 3, C]."""
    if torch.compiler.is_compiling():
        h, wd = t.shape[1:3]
        p = F.pad(t, (0, 0, 1, 1, 1, 1))
        out = None
        for dy in range(3):
            for dx in range(3):
                s = p[:, dy:dy + h, dx:dx + wd] * w[dy, dx]
                out = s if out is None else out + s
        return out + b
    x = t.permute(0, 3, 1, 2)                                           # channels_last NCHW view, no copy
    k = w.permute(2, 0, 1)[:, None].contiguous()
    return F.conv2d(x, k, b, padding=1, groups=x.shape[1]).permute(0, 2, 3, 1)


def _mm(x, w, b=None):
    sh = x.shape
    y = x.reshape(-1, sh[-1]) @ w
    if b is not None:
        y = y + b
    return y.view(*sh[:-1], w.shape[-1])


# ------------------------------------------------------------------ DCT on [B, H, W, C], float32
_MT = {}


def _mats(n, device, dt):
    key = (n, str(device), dt)
    m = _MT.get(key)
    if m is None:
        d = dct_matrix(n, device)
        m = (d.to(dt).contiguous(), d.t().to(dt).contiguous())
        _MT[key] = m
    return m


def _dct_mm(x, inverse, tf32):
    b, h, w, c = x.shape
    mh = _mats(h, x.device, torch.float32)[1 if inverse else 0]
    mw = _mats(w, x.device, torch.float32)[1 if inverse else 0]
    if tf32:
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
    y = torch.matmul(mw, x.reshape(b * h, w, c))                        # along W: [BH, W, C]
    y = torch.matmul(mh, y.view(b, h, w * c)).view(b, h, w, c)          # along H
    if tf32:
        torch.backends.cuda.matmul.allow_tf32 = old
    return y


def _fft_dim(x, dim, inverse):
    """dct_last / idct_last of fastdct.py along dim of x [B, H, W, C]."""
    y = x.movedim(dim, -1)
    y = FD.idct_last(y) if inverse else FD.dct_last(y)
    return y.movedim(-1, dim)


def warm(h, w, device, mode, levels=4):
    """Makes, eagerly, the DCT tables of the map sizes of a padded h x w frame (h, w multiples of 8; levels 1/1 to 1/8).
    Called before a compiled forward: a table made inside a CUDA-graph region (torch.compile max-autotune) would be a
    graph output that later replays overwrite."""
    for i in range(levels):
        a, b = h >> i, w >> i
        if mode in ("mm32", "tf32") or (mode == "fft2" and (a % 2 or b % 2)):
            _mats(a, device, torch.float32)
            _mats(b, device, torch.float32)
        elif mode == "fft2":
            F2.tables(a, b, device)


def dct(x, mode, inverse=False):
    if mode in ("mm32", "tf32") or (mode == "fft2" and (x.shape[1] % 2 or x.shape[2] % 2)):
        return _dct_mm(x, inverse, mode == "tf32")
    if mode == "fft2":
        return F2.idct2(x) if inverse else F2.dct2(x)
    y = _fft_dim(x, 2, inverse)
    return _fft_dim(y, 1, inverse).contiguous()


# ------------------------------------------------------------------ the block
NAMES = ("wqkv", "bqkv", "dwq", "dwqb", "wpo", "bpo", "temp", "wm", "bm", "win", "bin", "dwf", "dwfb", "wout", "bout")


def tb_args(tb):
    """The tensors of one TransformerBlock for tb_core, in NAMES order, and its static sizes."""
    return tuple(_g(tb, n) for n in NAMES), tb._f_meta


def window_attn(qkv, temp, wm, bm, hd, ws):
    """Channel attention in ws x ws blocks of the (reflect-padded) map, times mlp(v); qkv [B, H, W, 3C]."""
    b, h, w, c3 = qkv.shape
    c = c3 // 3
    ch = c // hd
    ph, pw = -h % ws, -w % ws
    if ph or pw:
        qkv = F.pad(qkv.permute(0, 3, 1, 2), (0, pw, 0, ph), mode="reflect").permute(0, 2, 3, 1)
    hx, wx = h + ph, w + pw
    h1, w1 = hx // ws, wx // ws
    t = qkv.reshape(b, h1, ws, w1, ws, 3, hd, ch).permute(5, 0, 1, 3, 6, 7, 2, 4).reshape(3, b * h1 * w1, hd, ch,
                                                                                            ws * ws)
    q, k, v = t[0] * temp, t[1], t[2]
    o = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    o = o * F.gelu(_mm(v, wm, bm))
    o = o.view(b, h1, w1, hd, ch, ws, ws).permute(0, 1, 5, 2, 6, 3, 4).reshape(b, hx, wx, c)
    return o[:, :h, :w] if (ph or pw) else o


def tb_core(x, wt, meta, mode):
    """One TransformerBlock on x [B, H, W, C] float32; wt = tb_args(tb)[0], meta = (hp, heads, window). The unit
    that is compiled (one graph per map size and width, shared by all blocks of a stage)."""
    wqkv, bqkv, dwq, dwqb, wpo, bpo, temp, wm, bm, win, bin_, dwf, dwfb, wout, bout = wt
    hp, hd, ws = meta
    dt = wqkv.dtype
    c = x.shape[-1]
    xd = dct(x, mode)
    n = F.layer_norm(xd, (c,), eps=1e-5).to(dt)
    qkv = dwconv(_mm(n, wqkv, bqkv), dwq, dwqb)
    a = window_attn(qkv, temp, wm, bm, hd, ws)
    xd = xd + (_mm(a, wpo).float() + bpo)
    x = dct(xd, mode, inverse=True)
    n = F.layer_norm(x, (c,), eps=1e-5).to(dt)
    hh = dwconv(_mm(n, win, bin_), dwf, dwfb)
    gg = F.gelu(hh[..., :hp]) * hh[..., hp:]
    return x + (_mm(gg, wout).float() + bout)


def tb_forward(tb, x, dt, mode, fn=tb_core):
    wt, meta = tb_args(tb)
    return fn(x, wt, meta, mode)


def stage(seq, x, dt, mode, fn=tb_core):
    for blk in seq:
        x = tb_forward(blk.trans2, tb_forward(blk.trans1, x, dt, mode, fn), dt, mode, fn)
    return x


def conv_nhwc(conv, x, dt, out=None):
    """A conv of the network on x [B, H, W, C] -> [B, H, W, C_out] (cudnn, channels-last)."""
    wt = getattr(conv, "_f_w", None)
    if wt is None or wt.dtype != dt:
        wt = conv.weight.to(dt)
    bias = None if conv.bias is None else conv.bias.to(dt)
    y = F.conv2d(x.permute(0, 3, 1, 2).to(dt), wt, bias, padding=conv.padding)
    return y.permute(0, 2, 3, 1)


def down(mod, x, dt):
    t = conv_nhwc(mod.body[0], x, dt)
    b, h, w, c = t.shape
    return t.reshape(b, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 5, 2, 4).reshape(b, h // 2, w // 2, 4 * c)


def up(mod, x, dt):
    t = conv_nhwc(mod.body[0], x, dt)
    b, h, w, c = t.shape
    return t.reshape(b, h, w, c // 4, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * w, c // 4)


@torch.no_grad()
def prepare(net, dt):
    for m in net.modules():
        if type(m).__name__ == "TransformerBlock":
            prepare_tb(m, dt)
        if isinstance(m, torch.nn.Conv2d):
            m.register_buffer("_f_w", m.weight.detach().to(dt).contiguous(memory_format=torch.channels_last),
                              persistent=False)


def forward(net, inp, dt, mode, fn=tb_core):
    """The whole network on inp [B, 3, H, W] (already padded), float32 out; fn runs one TransformerBlock (tb_core or
    its compiled version)."""
    x = conv_nhwc(net.patch_embed.proj, inp.permute(0, 2, 3, 1), dt).float()
    skips = []
    for enc, dn in zip(net.encoders, net.downs):
        x = stage(enc, x, dt, mode, fn)
        skips.append(x)
        x = down(dn, x, dt).float()
    x = stage(net.middle_blks, x, dt, mode, fn)
    for upm, red, dec, skip in zip(net.ups, net.reduce_chan, net.decoders, reversed(skips)):
        x = torch.cat([up(upm, x, dt).float(), skip], dim=-1)
        if isinstance(red, torch.nn.Conv2d):
            x = (_mm(x.to(dt), red._f_w[:, :, 0, 0].t()).float() + red.bias)
        x = stage(dec, x, dt, mode, fn)
    y = conv_nhwc(net.output, x, dt).float()
    return y.permute(0, 3, 1, 2) + inp
