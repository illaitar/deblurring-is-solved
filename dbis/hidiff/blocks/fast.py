"""dbisf-HI-Diff: the same network as blocks/transformer.py, run on channels-last token maps [B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare_* derive, once after loading, the
matrices the fast forward uses (non-persistent buffers, float32 and float16):
  * TransformerBlock without the prior (group > 1 levels): the LayerNorm scale and shift folded into the next 1x1
    conv (qkv, project_in): W diag(g) and W b (exact algebra); with the prior (latent level, group 1) the LayerNorm
    affine and the prior's modulation x * ln1(p) + ln2(p) become one per-image scale and shift on the normalised map
    (fused into the LayerNorm kernel), the 1x1 conv stays unfolded;
  * GDFN's hidden width padded with zero weights to a multiple of 8 (127 -> 128, 255 -> 256, 510 -> 512,
    1021 -> 1024), so that every product is aligned for the tensor cores (the padded channels are 0 and drop out);
  * MDTA as one Gram matrix [q, k]^T [q, k] per image (float16 inputs, float32 sums): q^T k and the norms of q and k,
    so the L2-normalised q and k are never written; softmax (float32) and project_out merged into one C x C matrix M,
    attention + projection = one product v M (the Restormer recipe of dbisf-Restormer);
  * HIM (cross-attention of the pixels to the n prior tokens): the query Linear, the keys of the tokens, the LayerNorm
    affine and the 1/sqrt(d) scale merged per image into one C x (heads n) matrix A, the values and the output
    projection into one (heads n) x C matrix B, so HIM = x + softmax_heads(xhat A + a) B + b_proj (exact algebra:
    two thin products per pixel instead of q, attention and projection);
  * depthwise 3x3 convs as nine shifted sums when compiled (inductor fuses them with the GELU gate), cudnn's
    channels-last depthwise conv in eager mode.
"""
import torch
import torch.nn.functional as F

DTS = {torch.float32: "32", torch.float16: "16"}


def _ceil8(n):
    return -(-n // 8) * 8


def _set(mod, name, t):
    """Non-persistent buffers (not in the state dict, so dbis and dbisf load the same file), float32 and float16."""
    t = t.detach().float().contiguous()
    for dt, s in DTS.items():
        mod.register_buffer(f"_{name}{s}", t.to(dt), persistent=False)


def _get(mod, name, dt):
    return getattr(mod, f"_{name}{DTS[dt]}")


def _ln_affine(norm):
    """(weight, bias, bias_free) of WithBias_LayerNorm / BiasFree_LayerNorm (float64)."""
    g = norm.weight.double()
    if hasattr(norm, "bias"):
        return g, norm.bias.double(), False
    return g, torch.zeros_like(g), True


@torch.no_grad()
def prepare_block(blk):
    """Derive the fast matrices of a TransformerBlock (blocks/transformer.py) from its weights."""
    at, ff = blk.attn, blk.ffn
    g1, b1, bias_free = _ln_affine(blk.norm1.body)
    g2, b2, _ = _ln_affine(blk.norm2.body)
    mod = hasattr(at, "ln1")                            # group 1: the prior modulates attention and FFN inputs
    w = at.qkv.weight.double()[:, :, 0, 0]              # [3C, C]
    if mod:
        _set(blk, "wqkv", w.t())
        bq = w.new_zeros(w.shape[0])
        _set(blk, "g1", g1)
        _set(blk, "b1", b1)
        _set(blk, "g2", g2)
        _set(blk, "b2", b2)
    else:
        _set(blk, "wqkv", (w * g1).t())                 # [C, 3C]
        bq = w @ b1
    if at.qkv.bias is not None:
        bq = bq + at.qkv.bias.double()
    _set(blk, "bqkv", bq)
    _set(blk, "dwqkv", at.qkv_dwconv.weight.double()[:, 0].permute(1, 2, 0))   # [3, 3, 3C]
    _set(blk, "wpo", at.project_out.weight.double()[:, :, 0, 0])               # [C_out, C]
    _set(blk, "temp", at.temperature.double().reshape(-1))
    wi = ff.project_in.weight.double()[:, :, 0, 0]      # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil8(hid)
    c = wi.shape[1]
    win = wi.new_zeros(2 * hp, c)
    win[:hid], win[hp:hp + hid] = wi[:hid], wi[hid:]
    bi = wi.new_zeros(wi.shape[0]) if mod else wi @ b2
    if ff.project_in.bias is not None:
        bi = bi + ff.project_in.bias.double()
    bin_ = wi.new_zeros(2 * hp)
    bin_[:hid], bin_[hp:hp + hid] = bi[:hid], bi[hid:]
    _set(blk, "win", win.t() if mod else (win * g2).t())                       # [C, 2 hp]
    _set(blk, "bin", bin_)
    dw = ff.dwconv.weight.double()[:, 0]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwp[:hid], dwp[hp:hp + hid] = dw[:hid], dw[hid:]
    _set(blk, "dwffn", dwp.permute(1, 2, 0))                                   # [3, 3, 2 hp]
    wo = ff.project_out.weight.double()[:, :, 0, 0]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(blk, "wout", wop.t())                                                 # [hp, C]
    if ff.project_out.bias is not None:
        _set(blk, "bout", ff.project_out.bias.double())
    if at.project_out.bias is not None:
        _set(blk, "bpo", at.project_out.bias.double())
    blk._fast_meta = (hp, 1e-5, bias_free, at.num_heads, mod)


@torch.no_grad()
def prepare_him(him):
    g, b, bias_free = _ln_affine(him.norm1.body)
    _set(him, "g1", g)
    _set(him, "b1", b)
    him._fast_meta = (1e-5, bias_free)


def dwconv(t, w):
    """Depthwise 3x3 conv, zero padding, of t [B, H, W, C] with w [3, 3, C]."""
    if torch.compiler.is_compiling():
        h, wd = t.shape[1:3]
        p = F.pad(t, (0, 0, 1, 1, 1, 1))
        out = None
        for dy in range(3):
            for dx in range(3):
                s = p[:, dy:dy + h, dx:dx + wd] * w[dy, dx]
                out = s if out is None else out + s
        return out
    x = t.permute(0, 3, 1, 2)
    k = w.permute(2, 0, 1)[:, None].contiguous()
    return F.conv2d(x, k, padding=1, groups=x.shape[1]).permute(0, 2, 3, 1)


def xhat(x, eps, bias_free):
    """The normalised map (no affine) in float32: (x - mean) / std, or x / std for the bias-free LayerNorm."""
    xf = x.float()
    if bias_free:
        return xf * torch.rsqrt(xf.var(-1, keepdim=True, unbiased=False) + eps)
    return F.layer_norm(xf, (xf.shape[-1],), eps=eps)


def _modvec(lin1, lin2, g, b, p):
    """Scale and shift of xhat for LayerNorm(g, b) followed by x * lin1(p) + lin2(p): [B, 1, 1, C] float32."""
    s = F.linear(p, lin1.weight.float(), None if lin1.bias is None else lin1.bias.float())
    t = F.linear(p, lin2.weight.float(), None if lin2.bias is None else lin2.bias.float())
    bb = p.shape[0]
    return (g * s).view(bb, 1, 1, -1), (b * s + t).view(bb, 1, 1, -1)


def block_forward(blk, x, dt, pm=None):
    """One TransformerBlock on x [B, H, W, C] in dtype dt; pm: the prior vector [B, 4 embed_dim] (float32) of the
    group-1 level, or None."""
    hp, eps, bias_free, nh, mod = blk._fast_meta
    b, h, w, c = x.shape
    ch = c // nh
    # ---- MDTA
    if mod:
        sa, ta = _modvec(blk.attn.ln1, blk.attn.ln2, _get(blk, "g1", torch.float32), _get(blk, "b1", torch.float32), pm)
        xn = (xhat(x, eps, bias_free) * sa + ta).to(dt)
    else:
        xn = xhat(x, eps, bias_free).to(dt)
    qkv = torch.addmm(_get(blk, "bqkv", dt), xn.reshape(-1, c), _get(blk, "wqkv", dt)).view(b, h, w, 3 * c)
    qkv = dwconv(qkv, _get(blk, "dwqkv", dt))
    t = qkv.reshape(b, h * w, 3 * c)
    qk = t[..., :2 * c]
    g = torch.bmm(qk.transpose(1, 2), qk, out_dtype=torch.float32) if dt != torch.float32 else \
        torch.bmm(qk.transpose(1, 2), qk)                                       # [B, 2C, 2C]
    n = torch.diagonal(g, dim1=1, dim2=2).clamp_min(0).sqrt().clamp_min(1e-12)   # |q_i|, |k_j|
    gqk = g[:, :c, c:].reshape(b, nh, ch, nh, ch)
    gqk = torch.diagonal(gqk, dim1=1, dim2=3).permute(0, 3, 1, 2)               # [B, heads, ch, ch]
    nq, nk = n[:, :c].view(b, nh, ch, 1), n[:, c:].view(b, nh, 1, ch)
    a = (gqk / (nq * nk) * _get(blk, "temp", torch.float32).view(1, nh, 1, 1)).softmax(-1)
    wpo = _get(blk, "wpo", torch.float32).view(c, nh, ch)
    m = torch.einsum("bhij,ohi->bhjo", a, wpo).reshape(b, c, c).to(dt)          # v @ m = project_out(attn @ v)
    v = t[..., 2 * c:]
    r = x.reshape(b, h * w, c)
    if hasattr(blk, "_bpo32"):
        r = r + _get(blk, "bpo", dt)
    x = (r + torch.bmm(v, m)).view(b, h, w, c)
    # ---- GDFN
    if mod:
        sf, tf = _modvec(blk.ffn.ln1, blk.ffn.ln2, _get(blk, "g2", torch.float32), _get(blk, "b2", torch.float32), pm)
        xn = (xhat(x, eps, bias_free) * sf + tf).to(dt)
    else:
        xn = xhat(x, eps, bias_free).to(dt)
    hh = torch.addmm(_get(blk, "bin", dt), xn.reshape(-1, c), _get(blk, "win", dt)).view(b, h, w, 2 * hp)
    wd = _get(blk, "dwffn", dt)
    gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp])) * dwconv(hh[..., hp:], wd[..., hp:])
    out = gg.reshape(-1, hp) @ _get(blk, "wout", dt)
    if hasattr(blk, "_bout32"):
        out = out + _get(blk, "bout", dt)
    return (x.reshape(-1, c) + out).view(b, h, w, c)


def him_forward(him, x, prior, dt):
    """HIM on x [B, H, W, C] with the prior tokens [B, n, 4 embed_dim] (float32)."""
    eps, bias_free = him._fast_meta
    b, h, w, c = x.shape
    nh = him.num_heads
    ch = c // nh
    n = prior.shape[1]
    # per image, float32: keys and values of the tokens, merged with the query Linear, the LayerNorm affine, the scale
    # and the output projection
    n2 = him.norm2.body
    if hasattr(n2, "bias"):
        pn = F.layer_norm(prior, (prior.shape[-1],), n2.weight.float(), n2.bias.float(), eps=1e-5)
    else:
        pn = prior * torch.rsqrt(prior.var(-1, keepdim=True, unbiased=False) + 1e-5) * n2.weight.float()
    kv = F.linear(pn, him.kv.weight.float(), None if him.kv.bias is None else him.kv.bias.float())
    k, v = kv.chunk(2, dim=-1)
    kh, vh = k.reshape(b, n, nh, ch), v.reshape(b, n, nh, ch)
    wq = him.q.weight.float().view(nh, ch, c)
    am = torch.einsum("hdc,bjhd->bchj", wq, kh) * him.scale                       # [B, C, heads, n]
    sb = torch.einsum("c,bchj->bhj", _get(him, "b1", torch.float32), am).reshape(b, 1, nh * n)
    if him.q.bias is not None:
        sb = sb + torch.einsum("hd,bjhd->bhj", him.q.bias.float().view(nh, ch), kh).reshape(b, 1, nh * n) * him.scale
    am = (am * _get(him, "g1", torch.float32).view(1, c, 1, 1)).reshape(b, c, nh * n)
    wp = him.proj.weight.float().view(c, nh, ch)
    bm = torch.einsum("bjhd,ohd->bhjo", vh, wp).reshape(b, nh * n, c)            # [B, heads n, C]
    xn = xhat(x, eps, bias_free).to(dt).reshape(b, h * w, c)
    s = torch.bmm(xn, am.to(dt), out_dtype=torch.float32) if dt != torch.float32 else torch.bmm(xn, am)
    pr = (s + sb).view(b, h * w, nh, n).softmax(-1).view(b, h * w, nh * n).to(dt)
    y = x.reshape(b, h * w, c) + torch.bmm(pr, bm.to(dt))
    if him.proj.bias is not None:
        y = y + him.proj.bias.to(dt)
    return y.view(b, h, w, c)


def layer_forward(layer, x, prior, dt):
    """BasicLayer: HIM with the prior tokens (group > 1), or the prior modulation in every block (group 1)."""
    pm = None
    if layer.group > 1:
        x = him_forward(layer.him, x, prior, dt)
    else:
        pm = prior
    for blk in layer.blocks:
        x = block_forward(blk, x, dt, pm)
    return x


def conv_nhwc(conv, x, dt):
    """A 3x3 conv of the network on x [B, H, W, C] -> [B, H, W, C_out] (cudnn, channels-last)."""
    y = F.conv2d(x.permute(0, 3, 1, 2), conv.weight.to(dt), None if conv.bias is None else conv.bias.to(dt),
                 padding=conv.padding)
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


def linear_nhwc(conv, x, dt):
    """A 1x1 conv on token maps."""
    w = conv.weight[:, :, 0, 0].t().to(dt)
    sh = x.shape
    y = x.reshape(-1, sh[-1]) @ w
    if conv.bias is not None:
        y = y + conv.bias.to(dt)
    return y.view(*sh[:-1], w.shape[1])
