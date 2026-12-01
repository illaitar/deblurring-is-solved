"""dbisf-Restormer: the same network as blocks/transformer.py, run on channels-last token maps [B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare(block) derives, once after loading, the
matrices the fast forward uses (non-persistent buffers, float32 and float16):
  * the LayerNorm scale and shift folded into the next 1x1 conv (qkv, project_in): W diag(g) and W b (exact algebra);
  * the hidden width of GDFN padded to a multiple of 8 (127 -> 128, 255 -> 256, 510 -> 512, 1021 -> 1024) with zero
    weights, so that every matrix product is aligned for the tensor cores (the padded channels are 0 and drop out);
  * the 1x1 convs as matrices, the depthwise 3x3 weights as [3, 3, C].
Forward of one block (MDTA + GDFN), the same function as the authors':
  * LayerNorm statistics in float32;
  * MDTA: one Gram matrix [q, k]^T [q, k] per image (float16 inputs, float32 sums) gives q^T k and the norms of q and
    k, so the L2-normalised q and k are never written; the c x c attention of each head (softmax in float32) and
    project_out are merged into one C x C matrix M, so the attention output and its projection are one product
    v M, added to the residual in the same call (addmm / baddbmm);
  * GDFN: project_in, the depthwise conv and the GELU gate (one fused kernel when compiled), project_out added to the
    residual in its product.
The depthwise 3x3 conv: a sum of nine shifted maps when compiled (torch.compile fuses it with the gate or with the
Gram's input), cudnn's channels-last depthwise conv in eager mode.
"""
import torch
import torch.nn.functional as F

DTS = {torch.float32: "32", torch.float16: "16", torch.bfloat16: "b16"}
RES_ADDMM = False     # True: the residual added inside the product (addmm/baddbmm); False: x + product (fused by inductor)


def _ceil8(n):
    return -(-n // 8) * 8


def _set(mod, name, t):
    """Non-persistent buffers (not in the state dict, so dbis and dbisf load the same file), float32 and float16."""
    t = t.detach().float().contiguous()
    for dt, s in ((torch.float32, "32"), (torch.float16, "16")):
        mod.register_buffer(f"_{name}{s}", t.to(dt), persistent=False)


def _get(mod, name, dt):
    return getattr(mod, f"_{name}{DTS[dt]}")


@torch.no_grad()
def prepare(blk):
    """Derive the fast matrices of a TransformerBlock (dbis/restormer/blocks/transformer.py) from its weights."""
    at, ff, n1, n2 = blk.attn, blk.ffn, blk.norm1, blk.norm2
    g1 = n1.weight.double()
    b1 = n1.bias.double() if n1.bias is not None else torch.zeros_like(g1)
    w = at.qkv.weight.double()[:, :, 0, 0]
    _set(blk, "wqkv", (w * g1).t())                                     # [C, 3C]
    bq = w @ b1
    if at.qkv.bias is not None:
        bq = bq + at.qkv.bias.double()
    _set(blk, "bqkv", bq)
    _set(blk, "dwqkv", at.qkv_dwconv.weight.double()[:, 0].permute(1, 2, 0))   # [3, 3, 3C]
    _set(blk, "wpo", at.project_out.weight.double()[:, :, 0, 0])        # [C_out, C]
    _set(blk, "temp", at.temperature.double().reshape(-1))
    # GDFN with the hidden width padded to a multiple of 8
    g2 = n2.weight.double()
    b2 = n2.bias.double() if n2.bias is not None else torch.zeros_like(g2)
    wi = ff.project_in.weight.double()[:, :, 0, 0]                      # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil8(hid)
    c = wi.shape[1]
    win = wi.new_zeros(2 * hp, c)
    win[:hid], win[hp:hp + hid] = wi[:hid], wi[hid:]
    bi = wi @ b2
    if ff.project_in.bias is not None:
        bi = bi + ff.project_in.bias.double()
    bin_ = wi.new_zeros(2 * hp)
    bin_[:hid], bin_[hp:hp + hid] = bi[:hid], bi[hid:]
    _set(blk, "win", (win * g2).t())                                    # [C, 2 hp]
    _set(blk, "bin", bin_)
    dw = ff.dwconv.weight.double()[:, 0]                                # [2 hid, 3, 3]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwp[:hid], dwp[hp:hp + hid] = dw[:hid], dw[hid:]
    _set(blk, "dwffn", dwp.permute(1, 2, 0))                            # [3, 3, 2 hp]
    wo = ff.project_out.weight.double()[:, :, 0, 0]                     # [C, hid]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(blk, "wout", wop.t())                                          # [hp, C]
    blk._fast_meta = (hp, n1.eps, n1.bias is None, at.num_heads, at.act,
                      None if ff.project_out.bias is None else 1)
    if ff.project_out.bias is not None:
        _set(blk, "bout", ff.project_out.bias.double())
    if at.project_out.bias is not None:
        _set(blk, "bpo", at.project_out.bias.double())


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


def _mm_add(res, a, w, bias=None):
    """res + a @ w (+ bias) over the last dim, one product with the residual added in it."""
    sh = res.shape
    r = res.reshape(-1, sh[-1])
    if bias is not None:
        r = r + bias
    if RES_ADDMM:
        return torch.addmm(r, a.reshape(-1, a.shape[-1]), w).view(sh)
    return (r + a.reshape(-1, a.shape[-1]) @ w).view(sh)


def block_forward(blk, x, dt):
    """One TransformerBlock on x [B, H, W, C] in dtype dt."""
    hp, eps, bias_free, nh, act, _ = blk._fast_meta
    b, h, w, c = x.shape
    ch = c // nh
    # ---- MDTA
    xn = layer_norm(x, eps, bias_free, dt)
    qkv = torch.addmm(_get(blk, "bqkv", dt), xn.reshape(-1, c), _get(blk, "wqkv", dt)).view(b, h, w, 3 * c)
    qkv = dwconv(qkv, _get(blk, "dwqkv", dt))
    t = qkv.reshape(b, h * w, 3 * c)
    qk = t[..., :2 * c]
    g = torch.bmm(qk.transpose(1, 2), qk, out_dtype=torch.float32) if dt != torch.float32 else \
        torch.bmm(qk.transpose(1, 2), qk)                               # [B, 2C, 2C]
    n = torch.diagonal(g, dim1=1, dim2=2).clamp_min(0).sqrt().clamp_min(1e-12)   # |q_i|, |k_j|
    gqk = g[:, :c, c:].reshape(b, nh, ch, nh, ch)
    gqk = torch.diagonal(gqk, dim1=1, dim2=3).permute(0, 3, 1, 2)       # [B, heads, ch, ch]
    nq, nk = n[:, :c].view(b, nh, ch, 1), n[:, c:].view(b, nh, 1, ch)
    a = gqk / (nq * nk) * _get(blk, "temp", torch.float32).view(1, nh, 1, 1)
    a = a.softmax(-1) if act == "softmax" else F.relu(a)
    wpo = _get(blk, "wpo", torch.float32).view(c, nh, ch)
    m = torch.einsum("bhij,ohi->bhjo", a, wpo).reshape(b, c, c).to(dt)    # v @ m = project_out(attn @ v)
    v = t[..., 2 * c:]
    r = x.reshape(b, h * w, c)
    if hasattr(blk, "_bpo32"):
        r = r + _get(blk, "bpo", dt)
    x = (torch.baddbmm(r, v, m) if RES_ADDMM else r + torch.bmm(v, m)).view(b, h, w, c)
    # ---- GDFN
    xn = layer_norm(x, eps, bias_free, dt)
    hh = torch.addmm(_get(blk, "bin", dt), xn.reshape(-1, c), _get(blk, "win", dt)).view(b, h, w, 2 * hp)
    wd = _get(blk, "dwffn", dt)
    # the two halves convolved apart: each is then read by one consumer only, so the gate fuses both convs
    gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp])) * dwconv(hh[..., hp:], wd[..., hp:])
    return _mm_add(x, gg, _get(blk, "wout", dt), _get(blk, "bout", dt) if hasattr(blk, "_bout32") else None)


def stage_forward(stage, x, dt):
    for blk in stage:
        x = block_forward(blk, x, dt)
    return x


def conv_nhwc(conv, x, dt):
    """A 3x3 conv of the network (no bias) on x [B, H, W, C] -> [B, H, W, C_out] (cudnn, channels-last)."""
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
    """A 1x1 conv (no bias) on token maps."""
    w = conv.weight[:, :, 0, 0].t().to(dt)
    sh = x.shape
    y = x.reshape(-1, sh[-1]) @ w
    if conv.bias is not None:
        y = y + conv.bias.to(dt)
    return y.view(*sh[:-1], w.shape[1])
