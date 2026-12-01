"""dbisf-LaKDNet: the same network as blocks/mixerblock.py, run on channels-last token maps [B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare(block) derives, once after loading, the
tensors the fast forward uses (non-persistent buffers, float32 and float16):
  * the scale and shift of norm2 folded into the FFN's project_in: W diag(g) and W b (exact algebra; norm1 is not
    folded: its output is also the residual of the three mixer steps);
  * the FFN hidden width padded to a multiple of 16 with zero weights (73/147/294/588 -> 80/160/304/592 for S,
    110/220/441/883 -> 112/224/448/896 for L): aligned matrix products and 16-channel blocks of the gate kernel, the
    padded channels are 0 and drop out;
  * the 1x1 convs as matrices [C_in, C_out], the depthwise kernels as [k, k, C].
Forward of one Mixerblock, the same function as the authors':
  * LayerNorm statistics in float32;
  * the depthwise 7x7 (mixer) and 3x3 (FFN) convs in our Triton kernels (blocks/triton_dw.py) with the GELU and the
    residual add, or the FFN gate, fused in (eager and compiled);
  * 1x1 convs as matrix products, residuals added in their epilogues by inductor.
"""
import os

import torch
import torch.nn.functional as F

try:
    from . import triton_dw as TD
except Exception:          # no triton: cudnn depthwise convs
    TD = None

DTS = {torch.float32: "32", torch.float16: "16", torch.bfloat16: "b16"}
# depthwise convs: "triton" (blocks/triton_dw.py, eager and compiled), "shift" (compiled: sums of shifted maps, fused by
# inductor; very slow to compile for the 7x7 convs), "cudnn"
DW = os.environ.get("LAKD_DW", "triton")
SHIFT_DW = DW == "shift"


def _use_triton(x):
    return DW == "triton" and TD is not None and x.is_cuda


def _ceil16(n):
    return -(-n // 16) * 16


def _set(mod, name, t):
    """Non-persistent buffers (not in the state dict, so dbis and dbisf load the same file), float32 and float16."""
    t = t.detach().float().contiguous()
    for dt, s in ((torch.float32, "32"), (torch.float16, "16")):
        mod.register_buffer(f"_{name}{s}", t.to(dt), persistent=False)


def _get(mod, name, dt):
    return getattr(mod, f"_{name}{DTS[dt]}")


def _ln_affine(n):
    b = n.body
    g = b.weight.double()
    return g, (b.bias.double() if hasattr(b, "bias") and b.bias is not None else torch.zeros_like(g)), \
        not hasattr(b, "bias")


@torch.no_grad()
def prepare(blk):
    """Derive the fast tensors of a Mixerblock (blocks/mixerblock.py) from its weights."""
    mx, ff = blk.mixer, blk.ffn
    g1, b1, bf1 = _ln_affine(blk.norm1)
    _set(blk, "g1", g1)
    _set(blk, "b1", b1)
    k = mx.dense_depth_1.kernel_size[0]
    for i in (1, 2):
        dw = getattr(mx, f"dense_depth_{i}")
        pw = getattr(mx, f"dense_point_{i}")
        _set(blk, f"dw{i}", dw.weight.double()[:, 0].permute(1, 2, 0))           # [k, k, C]
        if dw.bias is not None:
            _set(blk, f"dwb{i}", dw.bias.double())
        _set(blk, f"pw{i}", pw.weight.double()[:, :, 0, 0].t())                  # [C_in, C_out]
        _set(blk, f"pwb{i}", pw.bias.double() if pw.bias is not None else pw.weight.new_zeros(pw.weight.shape[0]))
    # FFN: norm2 folded into project_in, hidden padded to a multiple of 8
    g2, b2, bf2 = _ln_affine(blk.norm2)
    wi = ff.project_in.weight.double()[:, :, 0, 0]                               # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil16(hid)
    c = wi.shape[1]
    win = wi.new_zeros(2 * hp, c)
    win[:hid], win[hp:hp + hid] = wi[:hid], wi[hid:]
    bi = wi @ b2
    if ff.project_in.bias is not None:
        bi = bi + ff.project_in.bias.double()
    bin_ = wi.new_zeros(2 * hp)
    bin_[:hid], bin_[hp:hp + hid] = bi[:hid], bi[hid:]
    _set(blk, "win", (win * g2).t())                                             # [C, 2 hp]
    _set(blk, "bin", bin_)
    dw = ff.dwconv.weight.double()[:, 0]                                         # [2 hid, 3, 3]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwp[:hid], dwp[hp:hp + hid] = dw[:hid], dw[hid:]
    _set(blk, "dwffn", dwp.permute(1, 2, 0))                                     # [3, 3, 2 hp]
    if ff.dwconv.bias is not None:
        db = ff.dwconv.bias.double()
        dbp = db.new_zeros(2 * hp)
        dbp[:hid], dbp[hp:hp + hid] = db[:hid], db[hid:]
        _set(blk, "dwffnb", dbp)
    wo = ff.project_out.weight.double()[:, :, 0, 0]                              # [C, hid]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(blk, "wout", wop.t())                                                   # [hp, C]
    if ff.project_out.bias is not None:
        _set(blk, "bout", ff.project_out.bias.double())
    blk._fast_meta = (hp, k, bf1, bf2)


def dwconv(t, w, b=None):
    """Depthwise k x k conv, zero padding, of t [B, H, W, C] with w [k, k, C] (+ bias b [C])."""
    k = w.shape[0]
    p = k // 2
    if SHIFT_DW and torch.compiler.is_compiling():
        h, wd = t.shape[1:3]
        tp = F.pad(t, (0, 0, p, p, p, p))
        out = None
        for dy in range(k):
            for dx in range(k):
                s = tp[:, dy:dy + h, dx:dx + wd] * w[dy, dx]
                out = s if out is None else out + s
        return out if b is None else out + b
    x = t.permute(0, 3, 1, 2)                                                    # channels_last NCHW view, no copy
    kk = w.permute(2, 0, 1)[:, None].contiguous()
    return F.conv2d(x, kk, b, padding=p, groups=x.shape[1]).permute(0, 2, 3, 1)


def layer_norm(x, bias_free, dt, g=None, b=None):
    """Channel LayerNorm (eps 1e-5) of x [B, H, W, C], float32 statistics; affine g, b if given."""
    xf = x.float()
    var, mu = torch.var_mean(xf, -1, keepdim=True, correction=0)      # (F.layer_norm is slow in eager for C = 32)
    y = xf * torch.rsqrt(var + 1e-5) if bias_free else (xf - mu) * torch.rsqrt(var + 1e-5)
    if g is not None:
        y = y * g if bias_free else y * g + b
    return y.to(dt)


def _mm(a, w, bias=None):
    sh = a.shape
    y = a.reshape(-1, sh[-1]) @ w
    if bias is not None:
        y = y + bias
    return y.view(*sh[:-1], w.shape[1])


def block_forward(blk, x, dt):
    """One Mixerblock on x [B, H, W, C] in dtype dt."""
    hp, k, bf1, bf2 = blk._fast_meta
    gf = lambda n: _get(blk, n, dt)                                              # noqa: E731
    db1 = gf("dwb1") if hasattr(blk, "_dwb132") else None
    db2 = gf("dwb2") if hasattr(blk, "_dwb232") else None
    # ---- mixer (its "x" is the normalised block input n)
    n = layer_norm(x, bf1, dt, _get(blk, "g1", torch.float32), _get(blk, "b1", torch.float32))
    tri = _use_triton(x) and db1 is None and db2 is None
    s1 = TD.dw_gelu_add(n, _get(blk, "dw1", torch.float32), n) if tri else F.gelu(dwconv(n, gf("dw1"), db1)) + n
    s1 = n + F.gelu(_mm(s1, gf("pw1"), gf("pwb1")))
    s2 = TD.dw_gelu_add(s1, _get(blk, "dw2", torch.float32), n) if tri else F.gelu(dwconv(s1, gf("dw2"), db2)) + n
    xm = x + (n + F.gelu(_mm(s2, gf("pw2"), gf("pwb2"))))
    # ---- FFN (norm2 folded into project_in); the residual starts from the block input, as the authors'
    hh = _mm(layer_norm(xm, bf2, dt), gf("win"), gf("bin"))
    wd = gf("dwffn")
    if tri and not hasattr(blk, "_dwffnb32"):
        gg = TD.dw_gate(hh, _get(blk, "dwffn", torch.float32))
    elif hasattr(blk, "_dwffnb32"):
        bb = gf("dwffnb")
        gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp], bb[:hp])) * dwconv(hh[..., hp:], wd[..., hp:], bb[hp:])
    else:
        # the two halves convolved apart: each is read by one consumer only, so the gate fuses both convs
        gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp])) * dwconv(hh[..., hp:], wd[..., hp:])
    y = _mm(gg, gf("wout"), gf("bout") if hasattr(blk, "_bout32") else None)
    return x + y


def stage_forward(stage, x, dt):
    for blk in stage:
        x = block_forward(blk, x, dt)
    return x


@torch.no_grad()
def prepare_conv(conv):
    """Float32 / float16 copies of a plain conv's weights (k x k: [O, I, k, k]; 1x1: [I, O] matrix)."""
    if conv.kernel_size == (1, 1):
        _set(conv, "w", conv.weight[:, :, 0, 0].t())
    else:
        _set(conv, "w", conv.weight)
    if conv.bias is not None:
        _set(conv, "b", conv.bias)


def _cb(conv, dt):
    return _get(conv, "b", dt) if hasattr(conv, "_b32") else None


def conv_nhwc(conv, x, dt):
    """A k x k conv of the network on x [B, H, W, C] -> [B, H, W, C_out] (cudnn, channels-last)."""
    y = F.conv2d(x.permute(0, 3, 1, 2), _get(conv, "w", dt), _cb(conv, dt), padding=conv.padding)
    return y.permute(0, 2, 3, 1)


def down(mod, x, dt):
    """Downsample: 3x3 conv C -> C/2, then PixelUnshuffle(2), on token maps."""
    t = conv_nhwc(mod.body[0], x, dt)
    b, h, w, c = t.shape
    return t.reshape(b, h // 2, 2, w // 2, 2, c).permute(0, 1, 3, 5, 2, 4).reshape(b, h // 2, w // 2, 4 * c)


def up(mod, x, dt):
    """Upsample: 3x3 conv C -> 2C, then PixelShuffle(2), on token maps."""
    t = conv_nhwc(mod.body[0], x, dt)
    b, h, w, c = t.shape
    return t.reshape(b, h, w, c // 4, 2, 2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * w, c // 4)


def reduce_cat(conv, a, b, dt):
    """1x1 conv (no bias) of cat([a, b], channels) as two products, without writing the concatenation."""
    w = _get(conv, "w", dt)                                                       # [Ca + Cb, C_out]
    ca = a.shape[-1]
    y = _mm(a, w[:ca]) + _mm(b, w[ca:])
    return y if conv.bias is None else y + _cb(conv, dt)
