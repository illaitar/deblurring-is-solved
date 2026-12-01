"""dbisf-DiffIR: the same network as blocks/transformer.py and blocks/prior.py, run on channels-last token maps
[B, H, W, C].

The weights stay the authors' tensors (the same state dict as dbis); prepare(net) derives, once after loading, what the
fast forward uses (non-persistent buffers, float32 and float16):
  * the prior's 256 -> 2C "kernel" layers of all 38 DIRformer blocks stacked into one matrix, so the scales and shifts
    of every block come from one product of the IPR;
  * the IPR modulation x * k1 + k2 merged with the LayerNorm's own scale and shift (per image: a = g k1, c = b k1 + k2),
    applied in the LayerNorm kernel (float32 statistics);
  * the 1x1 convs as matrices, the depthwise 3x3 weights as [3, 3, C], float16 copies of every conv weight.
Forward of one block (MDTA + GDFN), the same function as the authors':
  * MDTA: one Gram matrix [q, k]^T [q, k] per image (float16 inputs, float32 sums) gives q^T k and the norms of q and
    k, so the L2-normalised q and k are never written; the c x c attention of each head (softmax in float32) and
    project_out are merged into one C x C matrix M, so the attention output and its projection are one product v M;
  * GDFN: project_in, the depthwise conv and the GELU gate (one fused kernel when compiled), project_out added to the
    residual.
The depthwise 3x3 conv: a sum of nine shifted maps when compiled (torch.compile fuses it with the gate or with the
Gram's input), cudnn's channels-last depthwise conv in eager mode.
The prior branch (CPEN at 1/4 resolution, 4 DDPM mean steps of a 2-layer MLP): convs in the run's precision, the MLPs in
float32.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DTS = {torch.float32: "32", torch.float16: "16", torch.bfloat16: "b16"}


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
def prepare_block(blk):
    """Derive the fast matrices of a TransformerBlock (dbis/diffir/blocks/transformer.py) from its weights."""
    at, ff, n1, n2 = blk.attn, blk.ffn, blk.norm1.body, blk.norm2.body
    c = at.qkv.weight.shape[1]
    for i, n in ((1, n1), (2, n2)):
        _set(blk, f"g{i}", n.weight)
        _set(blk, f"b{i}", n.bias if hasattr(n, "bias") else torch.zeros_like(n.weight))
    _set(blk, "wqkv", at.qkv.weight.double()[:, :, 0, 0].t())                 # [C, 3C]
    if at.qkv.bias is not None:
        _set(blk, "bqkv", at.qkv.bias)
    _set(blk, "dwqkv", at.qkv_dwconv.weight.double()[:, 0].permute(1, 2, 0))   # [3, 3, 3C]
    _set(blk, "wpo", at.project_out.weight.double()[:, :, 0, 0])              # [C_out, C]
    _set(blk, "temp", at.temperature.double().reshape(-1))
    wi = ff.project_in.weight.double()[:, :, 0, 0]                            # [2 hid, C]
    hid = wi.shape[0] // 2
    hp = _ceil8(hid)
    win = wi.new_zeros(2 * hp, c)
    win[:hid], win[hp:hp + hid] = wi[:hid], wi[hid:]
    _set(blk, "win", win.t())                                                 # [C, 2 hp]
    if ff.project_in.bias is not None:
        bi = ff.project_in.bias.double()
        bp = bi.new_zeros(2 * hp)
        bp[:hid], bp[hp:hp + hid] = bi[:hid], bi[hid:]
        _set(blk, "bin", bp)
    dw = ff.dwconv.weight.double()[:, 0]                                      # [2 hid, 3, 3]
    dwp = dw.new_zeros(2 * hp, 3, 3)
    dwp[:hid], dwp[hp:hp + hid] = dw[:hid], dw[hid:]
    _set(blk, "dwffn", dwp.permute(1, 2, 0))                                  # [3, 3, 2 hp]
    wo = ff.project_out.weight.double()[:, :, 0, 0]                           # [C, hid]
    wop = wo.new_zeros(wo.shape[0], hp)
    wop[:, :hid] = wo
    _set(blk, "wout", wop.t())                                                # [hp, C]
    if ff.project_out.bias is not None:
        _set(blk, "bout", ff.project_out.bias)
    if at.project_out.bias is not None:
        _set(blk, "bpo", at.project_out.bias)
    blk._fast_meta = (hp, at.num_heads)


@torch.no_grad()
def prepare_conv(conv):
    _set(conv, "w", conv.weight)
    if conv.bias is not None:
        _set(conv, "b", conv.bias)


@torch.no_grad()
def prepare(net, blocks):
    """net: DiffIR; blocks: its TransformerBlocks in a fixed order. Stacks the kernel layers into net._kall [N, 256]."""
    ks, o = [], 0
    for blk in blocks:
        prepare_block(blk)
        c = blk.attn.qkv.weight.shape[1]
        ks += [blk.attn.kernel[0].weight, blk.ffn.kernel[0].weight]
        blk._kofs = (o, o + 2 * c)
        o += 4 * c
    net.register_buffer("_kall", torch.cat(ks).float().t().contiguous(), persistent=False)   # [256, N]
    for m in net.modules():
        if isinstance(m, nn.Conv2d) and not any(m is x for b in blocks for x in b.modules()):
            prepare_conv(m)


def conv(mod, x, dt):
    """A conv of the network on NCHW x (any memory format), weights in dtype dt."""
    return F.conv2d(x, _get(mod, "w", dt), _get(mod, "b", dt) if hasattr(mod, "_b32") else None,
                    stride=mod.stride, padding=mod.padding, groups=mod.groups)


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
    x = t.permute(0, 3, 1, 2)                                                 # channels_last NCHW view, no copy
    k = w.permute(2, 0, 1)[:, None].contiguous()
    return F.conv2d(x, k, padding=1, groups=x.shape[1]).permute(0, 2, 3, 1)


def mod_norm(x, a, c, dt):
    """LayerNorm over the last dim (float32 statistics, eps 1e-5), then x a + c with a, c [B, C] (the LayerNorm's scale
    and shift merged with the prior's modulation)."""
    b, ch = x.shape[0], x.shape[-1]
    y = F.layer_norm(x.float(), (ch,), eps=1e-5)
    return (y * a.view(b, 1, 1, ch) + c.view(b, 1, 1, ch)).to(dt)


def _mod(blk, kv, i):
    """The merged scale and shift of norm i (1: attention, 2: FFN) of a block for the IPR's kernel outputs kv [B, N]."""
    o = blk._kofs[i - 1]
    c = blk._g132.shape[0]
    k1, k2 = kv[:, o:o + c], kv[:, o + c:o + 2 * c]
    g, b = _get(blk, f"g{i}", torch.float32), _get(blk, f"b{i}", torch.float32)
    return g * k1, b * k1 + k2


def block_forward(blk, x, kv, dt):
    """One TransformerBlock on x [B, H, W, C] in dtype dt; kv [B, N] float32 (all kernel outputs of the IPR)."""
    hp, nh = blk._fast_meta
    b, h, w, c = x.shape
    ch = c // nh
    # ---- MDTA
    xn = mod_norm(x, *_mod(blk, kv, 1), dt)
    qkv = xn.reshape(-1, c) @ _get(blk, "wqkv", dt)
    if hasattr(blk, "_bqkv32"):
        qkv = qkv + _get(blk, "bqkv", dt)
    qkv = dwconv(qkv.view(b, h, w, 3 * c), _get(blk, "dwqkv", dt))
    t = qkv.reshape(b, h * w, 3 * c)
    qk = t[..., :2 * c]
    g = torch.bmm(qk.transpose(1, 2), qk, out_dtype=torch.float32) if dt != torch.float32 else \
        torch.bmm(qk.transpose(1, 2), qk)                                     # [B, 2C, 2C]
    n = torch.diagonal(g, dim1=1, dim2=2).clamp_min(0).sqrt().clamp_min(1e-12)   # |q_i|, |k_j|
    gqk = g[:, :c, c:].reshape(b, nh, ch, nh, ch)
    gqk = torch.diagonal(gqk, dim1=1, dim2=3).permute(0, 3, 1, 2)             # [B, heads, ch, ch]
    nq, nk = n[:, :c].view(b, nh, ch, 1), n[:, c:].view(b, nh, 1, ch)
    a = (gqk / (nq * nk) * _get(blk, "temp", torch.float32).view(1, nh, 1, 1)).softmax(-1)
    wpo = _get(blk, "wpo", torch.float32).view(c, nh, ch)
    m = torch.einsum("bhij,ohi->bhjo", a, wpo).reshape(b, c, c).to(dt)        # v @ m = project_out(attn @ v)
    r = x.reshape(b, h * w, c)
    if hasattr(blk, "_bpo32"):
        r = r + _get(blk, "bpo", dt)
    x = (r + torch.bmm(t[..., 2 * c:], m)).view(b, h, w, c)
    # ---- GDFN
    xn = mod_norm(x, *_mod(blk, kv, 2), dt)
    hh = xn.reshape(-1, c) @ _get(blk, "win", dt)
    if hasattr(blk, "_bin32"):
        hh = hh + _get(blk, "bin", dt)
    hh = hh.view(b, h, w, 2 * hp)
    wd = _get(blk, "dwffn", dt)
    # the two halves convolved apart: each is then read by one consumer only, so the gate fuses both convs
    gg = F.gelu(dwconv(hh[..., :hp], wd[..., :hp])) * dwconv(hh[..., hp:], wd[..., hp:])
    y = gg.reshape(-1, hp) @ _get(blk, "wout", dt)
    if hasattr(blk, "_bout32"):
        y = y + _get(blk, "bout", dt)
    return (x.reshape(-1, c) + y).view(b, h, w, c)


def stage_forward(stage, x, kv, dt):
    for blk in stage:
        x = block_forward(blk, x, kv, dt)
    return x


def conv_nhwc(mod, x, dt):
    """A 3x3 conv of the network on x [B, H, W, C] -> [B, H, W, C_out] (cudnn, channels-last)."""
    return conv(mod, x.permute(0, 3, 1, 2), dt).permute(0, 2, 3, 1)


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


def linear_nhwc(cv, x, dt):
    """A 1x1 conv (no bias) on token maps."""
    w = _get(cv, "w", dt)[:, :, 0, 0].t()
    sh = x.shape
    y = x.reshape(-1, sh[-1]) @ w
    if hasattr(cv, "_b32"):
        y = y + _get(cv, "b", dt)
    return y.view(*sh[:-1], w.shape[1])


def _seq(seq, t, dt):
    """An nn.Sequential of Conv2d / LeakyReLU / ResBlock / AdaptiveAvgPool2d on NCHW t."""
    for m in seq:
        if isinstance(m, nn.Conv2d):
            t = conv(m, t, dt)
        elif isinstance(m, nn.LeakyReLU):
            t = F.leaky_relu(t, m.negative_slope)
        elif isinstance(m, nn.AdaptiveAvgPool2d):
            t = t.float().mean((2, 3))
        else:                                                                 # ResBlock: conv, LeakyReLU, conv, + x
            t = _seq(m.body, t, dt) + t
    return t


def _mlp(seq, v):
    """nn.Sequential of Linear / LeakyReLU / ResMLP in float32."""
    for m in seq:
        if isinstance(m, nn.Linear):
            v = F.linear(v, m.weight.float(), None if m.bias is None else m.bias.float())
        elif isinstance(m, nn.LeakyReLU):
            v = F.leaky_relu(v, m.negative_slope)
        else:
            v = _mlp(m.resmlp, v)
    return v


def prior(net, x, noise, dt):
    """IPR [B, 256] float32 of the padded input x [B, 3, H, W] float32 (the eval path of dbis/diffir/encoder.py)."""
    t = F.pixel_unshuffle(x.to(dt), 4).contiguous(memory_format=torch.channels_last)
    c = _mlp(net.condition.mlp, _seq(net.condition.E, t, dt).flatten(1))
    b = x.shape[0]
    ipr = noise.float()
    mp = float(net.denoise.max_period)
    for i in reversed(range(net.timesteps)):
        tt = torch.full((b, 1), i / mp, dtype=torch.float32, device=x.device)
        x0 = _mlp(net.denoise.resmlp, torch.cat([c, tt, ipr], 1))
        ipr = net.coef1[i] * x0 + net.coef2[i] * ipr
    return ipr
