"""dbisf-X-Restormer: the same network as blocks/transformer.py, run on channels-last token maps [B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare(block) derives, once after loading, the
matrices the fast forward uses (non-persistent buffers, float32 and float16):
  * every LayerNorm's scale and shift folded into the next 1x1 conv (qkv of both attentions, project_in of both
    feed-forwards): W diag(g) and W b (exact algebra);
  * the hidden width of both GDFNs padded to a multiple of 8 (127 -> 128, 255 -> 256, 510 -> 512, 1021 -> 1024) with
    zero weights, so that every matrix product is aligned for the tensor cores (the padded channels are 0);
  * the relative position embedding of OCAB as one table [46, d] (width and height) and two index maps [64, 144]: the
    rel_to_abs shifts of the authors are a fixed gather, found once by running their function on the index itself.
Forward of one block (MDTA, GDFN, OCAB, GDFN), the same function as the authors':
  * LayerNorm statistics in float32;
  * MDTA (as dbisf-Restormer): one Gram matrix [q, k]^T [q, k] per image (float32 sums) gives q^T k and the norms, so
    the L2-normalised q and k are never written; the c x c softmax of each head and project_out merged into one C x C
    matrix M: the attention output and its projection are one product v M;
  * OCAB: the query windows and the overlapping key/value windows as views of the token map (pad + unfold of the
    tensor, no nn.Unfold copy in channel-major order), the relative logits as (q s) R^T gathered by the index maps,
    and scaled_dot_product_attention with them as the additive bias;
  * GDFN: project_in, the depthwise conv and the GELU gate (fused when compiled), project_out added to the residual.
The depthwise 3x3 conv: a sum of nine shifted maps when compiled, cudnn's channels-last depthwise conv in eager mode.
"""
import torch
import torch.nn.functional as F

from .transformer import rel_to_abs

DTS = {torch.float32: "32", torch.float16: "16", torch.bfloat16: "b16"}
OCAB_SDPA = True      # eager: scaled_dot_product_attention; compiled (always) or False: product, softmax, product


def _ceil8(n):
    return -(-n // 8) * 8


def _set(mod, name, t, dts=(torch.float32, torch.float16)):
    """Non-persistent buffers (not in the state dict, so dbis and dbisf load the same file), float32 and float16."""
    t = t.detach()
    if t.is_floating_point():
        t = t.float().contiguous()
        for dt in dts:
            mod.register_buffer(f"_{name}{DTS[dt]}", t.to(dt), persistent=False)
    else:
        mod.register_buffer(f"_{name}", t.contiguous(), persistent=False)


def _get(mod, name, dt):
    return getattr(mod, f"_{name}{DTS[dt]}")


def _fold_ln(blk, norm, conv, name):
    """W diag(g) and W b of LayerNorm `norm` followed by the 1x1 conv `conv`: buffers w<name> [C, O], b<name> [O]."""
    ln = norm.body
    g = ln.weight.double()
    bb = ln.bias.double() if hasattr(ln, "bias") and ln.bias is not None else torch.zeros_like(g)
    w = conv.weight.double()[:, :, 0, 0]
    b = w @ bb
    if conv.bias is not None:
        b = b + conv.bias.double()
    return w * g, b


def _prep_ffn(blk, norm, ff, s):
    wi, bi = _fold_ln(blk, norm, ff.project_in, None)                   # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil8(hid)
    c = wi.shape[1]
    win = wi.new_zeros(2 * hp, c)
    win[:hid], win[hp:hp + hid] = wi[:hid], wi[hid:]
    bin_ = wi.new_zeros(2 * hp)
    bin_[:hid], bin_[hp:hp + hid] = bi[:hid], bi[hid:]
    _set(blk, f"win{s}", win.t())                                       # [C, 2 hp]
    _set(blk, f"bin{s}", bin_)
    dw = ff.dwconv.weight.double()[:, 0]                                # [2 hid, 3, 3]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwp[:hid], dwp[hp:hp + hid] = dw[:hid], dw[hid:]
    _set(blk, f"dw{s}", dwp.permute(1, 2, 0))                           # [3, 3, 2 hp]
    wo = ff.project_out.weight.double()[:, :, 0, 0]                     # [C, hid]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(blk, f"wout{s}", wop.t())                                      # [hp, C]
    if ff.project_out.bias is not None:
        _set(blk, f"bout{s}", ff.project_out.bias.double())
    return hp


@torch.no_grad()
def _abs_index(l, m):
    """f[y, j]: the column of the relative logits [.., l, m] that rel_to_abs puts at absolute key position j for
    query y (found by running it on the column index itself)."""
    x = (torch.arange(m, dtype=torch.float64) + 1).expand(1, l, m).clone()
    f = rel_to_abs(x)[0].round().long() - 1                             # [l, r]
    assert (f >= 0).all(), "rel_to_abs gave a padded position"
    return f


@torch.no_grad()
def prepare(blk):
    """Derive the fast matrices of a TransformerBlock (dbis/xrestormer/blocks/transformer.py) from its weights."""
    ca, sa = blk.channel_attn, blk.spatial_attn
    eps = 1e-5
    bias_free = not hasattr(blk.norm1.body, "bias")
    # ---- MDTA (channel attention)
    w, b = _fold_ln(blk, blk.norm1, ca.qkv, None)
    _set(blk, "wqkv", w.t())                                            # [C, 3C]
    _set(blk, "bqkv", b)
    _set(blk, "dwqkv", ca.qkv_dwconv.weight.double()[:, 0].permute(1, 2, 0))   # [3, 3, 3C]
    _set(blk, "wpo", ca.project_out.weight.double()[:, :, 0, 0])        # [C_out, C]
    _set(blk, "temp", ca.temperature.double().reshape(-1))
    if ca.qkv_dwconv.bias is not None or ca.project_out.bias is not None:
        raise NotImplementedError("dbisf-X-Restormer: bias=True is not handled")
    # ---- GDFNs
    hp1 = _prep_ffn(blk, blk.norm2, blk.channel_ffn, "c")
    hp2 = _prep_ffn(blk, blk.norm4, blk.spatial_ffn, "s")
    # ---- OCAB
    w, b = _fold_ln(blk, blk.norm3, sa.qkv, None)
    _set(blk, "wsqkv", w.t())                                           # [C, 3 ci]
    _set(blk, "bsqkv", b)
    _set(blk, "wspo", sa.project_out.weight.double()[:, :, 0, 0].t())   # [ci, C]
    if sa.project_out.bias is not None:
        _set(blk, "bspo", sa.project_out.bias.double())
    rp = sa.rel_pos_emb
    m = rp.rel_width.shape[0]                                           # 2 * ow - 1
    _set(blk, "rel", torch.cat([rp.rel_width.double(), rp.rel_height.double()], 0).t())   # [d, 2m]
    p, ow = sa.window_size, sa.overlap_win_size
    f = _abs_index(p, m)                                                # [p, ow]
    xq, yq = torch.arange(p).repeat_interleave(p), torch.arange(p).repeat(p)          # query q = x p + y
    ik, jk = torch.arange(ow).repeat_interleave(ow), torch.arange(ow).repeat(ow)      # key k = i ow + j
    idx_w = f[yq[:, None], jk[None, :]]                                 # [p p, ow ow]: width logit of (y, j)
    idx_h = f[xq[:, None], ik[None, :]] + m                             # height logit of (x, i)
    dev = rp.rel_width.device
    _set(blk, "idxw", idx_w.to(dev))
    _set(blk, "idxh", idx_h.to(dev))
    blk._fast_meta = (eps, bias_free, ca.num_heads, hp1, hp2, sa.num_spatial_heads, sa.dim_head, p, ow, sa.scale)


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
    x = t.permute(0, 3, 1, 2)                                           # channels_last NCHW view, no copy
    k = w.permute(2, 0, 1)[:, None].contiguous()
    return F.conv2d(x, k, padding=1, groups=x.shape[1]).permute(0, 2, 3, 1)


def layer_norm(x, eps, bias_free, dt):
    xf = x.float()
    if bias_free:
        y = xf * torch.rsqrt(xf.var(-1, keepdim=True, unbiased=False) + eps)
    else:
        y = F.layer_norm(xf, (xf.shape[-1],), eps=eps)
    return y.to(dt)


def _lin(x, w, b=None):
    sh = x.shape
    y = x.reshape(-1, sh[-1]) @ w if b is None else torch.addmm(b, x.reshape(-1, sh[-1]), w)
    return y.view(*sh[:-1], w.shape[-1])


def _gdfn(blk, x, s, hp, eps, bias_free, dt):
    xn = layer_norm(x, eps, bias_free, dt)
    hh = _lin(xn, _get(blk, f"win{s}", dt), _get(blk, f"bin{s}", dt))
    wd = _get(blk, f"dw{s}", dt)
    # the two halves convolved apart: each is then read by one consumer only, so the gate fuses both convs
    gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp])) * dwconv(hh[..., hp:], wd[..., hp:])
    y = x + _lin(gg, _get(blk, f"wout{s}", dt))
    if hasattr(blk, f"_bout{s}32"):
        y = y + _get(blk, f"bout{s}", dt)
    return y


def _mdta(blk, x, nh, eps, bias_free, dt):
    b, h, w, c = x.shape
    ch = c // nh
    xn = layer_norm(x, eps, bias_free, dt)
    qkv = _lin(xn, _get(blk, "wqkv", dt), _get(blk, "bqkv", dt))
    qkv = dwconv(qkv, _get(blk, "dwqkv", dt))
    t = qkv.reshape(b, h * w, 3 * c)
    qk = t[..., :2 * c]
    g = torch.bmm(qk.transpose(1, 2), qk, out_dtype=torch.float32) if dt != torch.float32 else \
        torch.bmm(qk.transpose(1, 2), qk)                               # [B, 2C, 2C]
    n = torch.diagonal(g, dim1=1, dim2=2).clamp_min(0).sqrt().clamp_min(1e-12)   # |q_i|, |k_j|
    gqk = g[:, :c, c:].reshape(b, nh, ch, nh, ch)
    gqk = torch.diagonal(gqk, dim1=1, dim2=3).permute(0, 3, 1, 2)       # [B, heads, ch, ch]
    nq, nk = n[:, :c].view(b, nh, ch, 1), n[:, c:].view(b, nh, 1, ch)
    a = (gqk / (nq * nk) * _get(blk, "temp", torch.float32).view(1, nh, 1, 1)).softmax(-1)
    wpo = _get(blk, "wpo", torch.float32).view(c, nh, ch)
    m = torch.einsum("bhij,ohi->bhjo", a, wpo).reshape(b, c, c).to(dt)    # v @ m = project_out(attn @ v)
    v = t[..., 2 * c:]
    return (x.reshape(b, h * w, c) + torch.bmm(v, m)).view(b, h, w, c)


def _ocab(blk, x, meta, dt):
    eps, bias_free, _, _, _, hd, d, p, ow, scale = meta
    b, h, w, c = x.shape
    ci = hd * d
    nh, nw = h // p, w // p
    xn = layer_norm(x, eps, bias_free, dt)
    qkv = _lin(xn, _get(blk, "wsqkv", dt), _get(blk, "bsqkv", dt))     # [B, H, W, 3 ci]
    q = qkv[..., :ci].reshape(b, nh, p, nw, p, hd, d).permute(0, 1, 3, 5, 2, 4, 6).reshape(b * nh * nw, hd, p * p, d)
    q = q * scale
    pd = (ow - p) // 2
    kv = F.pad(qkv[..., ci:], (0, 0, pd, pd, pd, pd))                  # zero padding, as nn.Unfold
    kv = kv.unfold(1, ow, p).unfold(2, ow, p)                           # [B, nh, nw, 2 ci, ow, ow]
    kv = kv.permute(0, 1, 2, 4, 5, 3).reshape(b * nh * nw, ow * ow, 2, hd, d)
    k = kv[:, :, 0].transpose(1, 2)                                     # [N, hd, ow ow, d]
    v = kv[:, :, 1].transpose(1, 2)
    lg = q @ _get(blk, "rel", dt)                                       # [N, hd, p p, 2m]
    n_ = lg.shape[0]
    iw = blk._idxw.expand(n_, hd, -1, -1)
    ih = blk._idxh.expand(n_, hd, -1, -1)
    bias = torch.gather(lg, -1, iw) + torch.gather(lg, -1, ih)          # [N, hd, p p, ow ow]
    if OCAB_SDPA and not torch.compiler.is_compiling():
        # eager only: inside an inductor graph the memory-efficient kernel fails ("cutlassF: no kernel found to
        # launch"), and there the explicit form below is fused (gather + add + softmax in one kernel)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=1.0)
    else:
        a = (q @ k.transpose(-2, -1) + bias).float().softmax(-1).to(dt)
        o = a @ v
    o = o.reshape(b, nh, nw, hd, p, p, d).permute(0, 1, 4, 2, 5, 3, 6).reshape(b, h, w, ci)
    y = x + _lin(o, _get(blk, "wspo", dt))
    if hasattr(blk, "_bspo32"):
        y = y + _get(blk, "bspo", dt)
    return y


def block_forward(blk, x, dt):
    """One TransformerBlock on x [B, H, W, C] in dtype dt."""
    meta = blk._fast_meta
    eps, bias_free, nh, hp1, hp2 = meta[:5]
    x = _mdta(blk, x, nh, eps, bias_free, dt)
    x = _gdfn(blk, x, "c", hp1, eps, bias_free, dt)
    x = _ocab(blk, x, meta, dt)
    return _gdfn(blk, x, "s", hp2, eps, bias_free, dt)


def stage_forward(stage, x, dt):
    for blk in stage:
        x = block_forward(blk, x, dt)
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
