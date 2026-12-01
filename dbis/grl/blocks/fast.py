"""The fast path of GRL (dbisf-GRL-B, dbisf-GRL-Btiled): the same network as stage.py / attention.py, computed
differently.

  * Constants once (biases()): the continuous relative-position bias of every attention (16 * sigmoid(CPB
    MLP(table))[index], which AffineTransform computes in every call) and the clamped logit scales, folded into the
    attention call. Per input size (borders(), on the GPU): the shift masks of the windows and stripes where they are
    not zero (the last row and column of the grid); the other windows need no mask.
  * Attention as scaled_dot_product_attention (fused, the attention maps never written to memory): the cosine
    similarity as normalised q (times the head's logit scale) against normalised k, the bias as the additive mask, head
    size padded from 30 to 32 with zeros (the fused kernels need a multiple of 8). The windows and stripes on the
    border of the grid are computed a second time with bias + shift mask and written over the first result.
  * float16 for every linear layer, conv and attention, from float16 copies of the weights made once
    (setup()); the residual stream, the LayerNorms, the L2 normalisation of q and k and the pooling in float32. The
    last stage's 3x3 conv (outputs above 1e5 on GoPro, past the float16 range) runs on its input / 32 with its bias /
    32 and is scaled back in float32. Under any outer autocast the path keeps its own precision.
  * Layouts without copies: the token map [B, H*W, C] is used as a channels_last [B, C, H, W] view by the convs.
The network output is checked for non-finite values by GRL (net.py) and then recomputed in float32.
"""
import math

import torch
import torch.nn.functional as F

from .ops import relative_coords_table, relative_position_index

PAD_HD = 32          # head size 30 padded for the fused attention kernels
LAST_CONV_SCALE = 32.0


def _h(t):
    return None if t is None else t.detach().to(torch.float16).contiguous()


def _pad_to(t, dim, n):
    """Zeros appended along dim up to size n (exact: the extra channels of the CAB are 0 before and after the GELU)."""
    pad = [0, 0] * (t.dim() - 1 - dim) + [0, n - t.shape[dim]]
    return F.pad(t, pad)


def setup(net):
    """float16 copies of the weights of every block and stage conv (not registered: the state dict is unchanged).
    The CAB's 45 hidden channels padded to 48 with zeros (cuDNN pads channels to a multiple of 8 in every call)."""
    w = {}
    for si, layer in enumerate(net.layers):
        for bi, blk in enumerate(layer.blocks):
            a = blk.attn
            cab = blk.conv.cab
            ca = cab[3].attention
            hid = -(-cab[0].out_channels // 8) * 8
            w[(si, bi)] = {
                "qkv_w": _h(a.qkv.body.weight), "qkv_b": _h(a.qkv.body.bias),
                "anc_w": _h(a.anchor.body[0].reduction.weight), "anc_b": _h(a.anchor.body[0].reduction.bias),
                "proj_w": _h(a.proj.weight), "proj_b": _h(a.proj.bias),
                "c1_w": _h(_pad_to(cab[0].weight, 0, hid)).to(memory_format=torch.channels_last),
                "c1_b": _h(_pad_to(cab[0].bias, 0, hid)),
                "c2_w": _h(_pad_to(cab[2].weight, 1, hid)).to(memory_format=torch.channels_last), "c2_b": _h(cab[2].bias),
                "ca1_w": ca[1].weight.detach().float().flatten(1), "ca1_b": ca[1].bias.detach().float(),
                "ca2_w": ca[3].weight.detach().float().flatten(1), "ca2_b": ca[3].bias.detach().float(),
                "fc1_w": _h(blk.mlp.fc1.weight), "fc1_b": _h(blk.mlp.fc1.bias),
                "fc2_w": _h(blk.mlp.fc2.weight), "fc2_b": _h(blk.mlp.fc2.bias),
            }
        s = LAST_CONV_SCALE if si == len(net.layers) - 1 else 1.0
        w[si] = {"w": _h(layer.conv.weight).to(memory_format=torch.channels_last), "b": _h(layer.conv.bias / s),
                 "s": s}
    w["after_w"] = _h(net.conv_after_body.weight).to(memory_format=torch.channels_last)
    w["after_b"] = _h(net.conv_after_body.bias)
    return w


def _bias(tr, table, index, n1, n2, h):
    dev = tr.logit_scale.device
    b = tr.cpb_mlp(table.to(dev)).view(-1, h)[index.to(dev).view(-1)]
    return (16 * torch.sigmoid(b.view(n1, n2, h).permute(2, 0, 1))).contiguous()      # [h, n1, n2], float32


def _scale(tr):
    return torch.clamp(tr.logit_scale, max=math.log(1.0 / 0.01)).exp().view(1, -1, 1, 1).float()


@torch.no_grad()
def biases(net):
    """The constants of every block that do not depend on the input size (stripe_groups None: the stripes have a fixed
    size): logit scales and relative-position biases (float16, [1, h, n1, n2]), layout parameters."""
    p = {}
    for si, layer in enumerate(net.layers):
        for bi, blk in enumerate(layer.blocks):
            wa, sa = blk.attn.window_attn, blk.attn.stripe_attn
            if any(g is not None for g in sa.stripe_groups):
                raise NotImplementedError("fast path: stripe_groups None only (GRL-B)")
            hw, hs = wa.num_heads, sa.num_heads
            ws = tuple(wa.window_size)
            nw = ws[0] * ws[1]
            ss = tuple(sa.stripe_size)
            sh = tuple(s // 2 for s in ss) if sa.stripe_shift else (0, 0)
            df = sa.anchor_window_down_factor
            n1, n2 = ss[0] * ss[1], (ss[0] // df) * (ss[1] // df)
            table_s = relative_coords_table(list(ss), (0, 0), df)
            p[(si, bi)] = {
                "ws": ws, "wshift": wa.shift_size, "hw": hw, "ss": ss, "sshift": sh,
                "ass": (ss[0] // df, ss[1] // df), "ash": tuple(s // df for s in sh), "hs": hs,
                "type": "sv" if blk.stripe_type == "W" else "sh",
                "w_scale": _scale(wa.attn_transform),
                "w_bias": _bias(wa.attn_transform, relative_coords_table(list(ws)), relative_position_index(list(ws)),
                                nw, nw, hw).to(torch.float16)[None],
                "s1_scale": _scale(sa.attn_transform1), "s2_scale": _scale(sa.attn_transform2),
                "s1_bias": _bias(sa.attn_transform1, table_s, relative_position_index(list(ss), df, False), n2, n1,
                                 hs).to(torch.float16)[None],
                "s2_bias": _bias(sa.attn_transform2, table_s, relative_position_index(list(ss), df, True), n1, n2,
                                 hs).to(torch.float16)[None]}
    return p


def _regions(res, ws, shift, dev):
    """The authors' shift-mask region ids (_fill_window), [windows, ws0 * ws1], on the device."""
    img = torch.zeros(res, device=dev)
    hs = (slice(0, -ws[0]), slice(-ws[0], -shift[0]), slice(-shift[0], None))
    wsl = (slice(0, -ws[1]), slice(-ws[1], -shift[1]), slice(-shift[1], None))
    cnt = 0
    for h in hs:
        for w in wsl:
            img[h, w] = cnt
            cnt += 1
    return img.view(res[0] // ws[0], ws[0], res[1] // ws[1], ws[1]).permute(0, 2, 1, 3).reshape(-1, ws[0] * ws[1])


def _border(rq, rk):
    """Windows whose mask (-100 where the query and key regions differ) is not all zero: (indices, masks [nb, 1, n1,
    n2] float16). Only windows with a region other than 0 can have one (the last row and column of the grid)."""
    cand = torch.nonzero((rq != 0).any(1) | (rk != 0).any(1)).flatten()
    m = rq[cand][:, :, None] != rk[cand][:, None, :]
    keep = m.flatten(1).any(1)
    return cand[keep], (m[keep].to(torch.float16) * -100.0).unsqueeze(1).contiguous()


@torch.no_grad()
def borders(net, x_size, dev):
    """The shift masks of a feature map of x_size, kept for the border windows only: window, and anchor-to-stripe /
    stripe-to-anchor for horizontal (sh) and vertical (sv) stripes (the masks of the authors' set_table_index_mask)."""
    ws = tuple(net.window_size)
    rw = _regions(x_size, ws, tuple(w // 2 for w in ws), dev)
    out = {"w": _border(rw, rw)}
    df = net.anchor_window_down_factor
    for v, ss in (("sh", tuple(net.stripe_size)), ("sv", tuple(net.stripe_size[::-1]))):
        sh = tuple(s // 2 for s in ss)
        rs = _regions(x_size, ss, sh, dev)
        ra = _regions(tuple(s // df for s in x_size), tuple(s // df for s in ss), tuple(s // df for s in sh), dev)
        out[f"{v}_a2w"], out[f"{v}_w2a"] = _border(ra, rs), _border(rs, ra)
    return out


def _pick(d, bd):
    """The border masks one block uses: window (shifted windows), a2w / w2a of its stripe type (shifted stripes)."""
    st = d["sshift"][0] or d["sshift"][1]
    return (bd["w"] if d["wshift"] else None, bd[d["type"] + "_a2w"] if st else None,
            bd[d["type"] + "_w2a"] if st else None)


def _sdpa(q, k, v, bias):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.expand(q.shape[0], -1, -1, -1), scale=1.0)


def _windows(t, ws, parts, nh):
    """[B, H, W, parts * nh * d] -> [parts, B * nwin, nh, ws0 * ws1, d]."""
    b, hh, ww, c = t.shape
    d = c // (parts * nh)
    t = t.view(b, hh // ws[0], ws[0], ww // ws[1], ws[1], parts, nh, d)
    return t.permute(5, 0, 1, 3, 6, 2, 4, 7).reshape(parts, -1, nh, ws[0] * ws[1], d)


def _unwindows(o, b, x_size, ws):
    """[B * nwin, nh, ws0 * ws1, d] -> [B, H, W, nh * d]."""
    hh, ww = x_size
    nh, d = o.shape[1], o.shape[-1]
    o = o.view(b, hh // ws[0], ww // ws[1], nh, ws[0], ws[1], d)
    return o.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, hh, ww, nh * d)


def _roll(t, s, sign):
    return torch.roll(t, shifts=(sign * s[0], sign * s[1]), dims=(1, 2)) if s[0] or s[1] else t


def mixed_attention(w, d, brd, x16, x32, x_size):
    """MixedAttention.forward on x [B, L, C]: float16 in, float16 out [B, L, C]."""
    b, length, c = x16.shape
    hh, ww = x_size
    qkv = F.linear(x16, w["qkv_w"], w["qkv_b"]).view(b, hh, ww, 3 * c)
    qkv_w, qkv_s = qkv[..., :3 * c // 2], qkv[..., 3 * c // 2:]
    # window attention
    ws, s = d["ws"], d["wshift"]
    t = _windows(_roll(qkv_w, (s, s), -1), ws, 3, d["hw"])
    o = _attend_b(t[0], t[1], t[2], d["w_scale"], d["w_bias"], brd[0], b)
    xw = _roll(_unwindows(o, b, x_size, ws), (s, s), 1)
    # anchors: 4x4 average pooling (float32), then the linear map to C / 2
    df = d["ss"][0] // d["ass"][0]
    xa = F.avg_pool2d(x32.view(b, hh, ww, c).permute(0, 3, 1, 2), df, df).permute(0, 2, 3, 1)
    anchor = F.linear(xa.to(torch.float16), w["anc_w"], w["anc_b"])            # [B, H/df, W/df, C/2]
    # anchored stripe attention
    ss, sh, ass, ash = d["ss"], d["sshift"], d["ass"], d["ash"]
    t = _windows(_roll(qkv_s, sh, -1), ss, 3, d["hs"])
    a = _windows(_roll(anchor, ash, -1), ass, 1, d["hs"])[0]
    xs = _attend_b(a, t[1], t[2], d["s1_scale"], d["s1_bias"], brd[1], b)
    xs = _attend_b(t[0], a, xs, d["s2_scale"], d["s2_bias"], brd[2], b)
    xs = _roll(_unwindows(xs, b, x_size, ss), sh, 1)
    y = torch.cat([xw, xs], dim=-1).view(b, length, c)
    return F.linear(y, w["proj_w"], w["proj_b"])


def _attend_b(q, k, v, scale, bias, border, b):
    """q [N, h, n1, 30], k / v [N, h, n2, 30] (float16; N = b * windows, the windows of image i in rows
    i * nwin .. (i + 1) * nwin - 1) -> [N, h, n1, 30]: softmax(cos(q, k) * scale + bias (+ the shift mask on the
    border windows)) v."""
    q = (F.normalize(q.float(), dim=-1) * scale).to(torch.float16)
    k = F.normalize(k.float(), dim=-1).to(torch.float16)
    hd = q.shape[-1]
    pad = PAD_HD - hd
    q, k, v = F.pad(q, (0, pad)), F.pad(k, (0, pad)), F.pad(v, (0, pad))
    out = _sdpa(q, k, v, bias)
    if border is not None:
        idx, m = border
        nb = idx.numel()

        def sel(t):
            return t.view(b, -1, *t.shape[1:])[:, idx].flatten(0, 1)
        mb = (bias + m).unsqueeze(0).expand(b, -1, -1, -1, -1).flatten(0, 1)
        ob = F.scaled_dot_product_attention(sel(q), sel(k), sel(v), attn_mask=mb, scale=1.0)
        out = out.view(b, -1, *out.shape[1:]).index_copy(1, idx, ob.view(b, nb, *ob.shape[1:])).flatten(0, 1)
    return out[..., :hd]


def _cl(t, x_size):
    """[B, L, C] -> the channels_last [B, C, H, W] view of the same memory."""
    b, _, c = t.shape
    return t.view(b, *x_size, c).permute(0, 3, 1, 2)


def _tokens(t):
    """channels_last [B, C, H, W] -> [B, L, C] (a view when t is channels_last)."""
    b, c = t.shape[:2]
    return t.permute(0, 2, 3, 1).reshape(b, -1, c)


def cab(w, x16, x_size):
    y = F.conv2d(_cl(x16, x_size), w["c1_w"], w["c1_b"], padding=1)
    y = F.conv2d(F.gelu(y), w["c2_w"], w["c2_b"], padding=1)
    m = y.float().mean((2, 3))                                                    # channel attention, float32
    m = torch.sigmoid(F.linear(F.relu(F.linear(m, w["ca1_w"], w["ca1_b"])), w["ca2_w"], w["ca2_b"]))
    return _tokens(y) * m.to(torch.float16)[:, None, :]


def block(blk, w, d, brd, x, x_size):
    """EfficientMixAttnTransformerBlock.forward, x float32 [B, L, C]."""
    x16 = x.to(torch.float16)
    a = mixed_attention(w, d, brd, x16, x, x_size)
    x = x + F.layer_norm(a.float(), blk.norm1.normalized_shape, blk.norm1.weight, blk.norm1.bias, blk.norm1.eps) \
        + cab(w, x16, x_size).float()
    h = F.linear(F.gelu(F.linear(x.to(torch.float16), w["fc1_w"], w["fc1_b"])), w["fc2_w"], w["fc2_b"])
    return x + F.layer_norm(h.float(), blk.norm2.normalized_shape, blk.norm2.weight, blk.norm2.bias, blk.norm2.eps)


def features(net, w, p, bd, x_first):
    """GRLEncoder.features (the last stage only), x_first float32 [B, C, H, W] -> float32 [B, C, H, W] (norm_end)."""
    b, c, hh, ww = x_first.shape
    x_size = (hh, ww)
    x = net.norm_start(x_first.flatten(2).transpose(1, 2).float())
    for si, layer in enumerate(net.layers):
        res = x
        for bi, blk in enumerate(layer.blocks):
            d = p[(si, bi)]
            res = block(blk, w[(si, bi)], d, _pick(d, bd), res, x_size)
        ws = w[si]
        inp = res.to(torch.float16) if ws["s"] == 1.0 else (res / ws["s"]).to(torch.float16)
        y = F.conv2d(_cl(inp, x_size), ws["w"], ws["b"], padding=1)
        x = _tokens(y).float() * ws["s"] + x
    x = net.norm_end(x)
    return x.view(b, hh, ww, c).permute(0, 3, 1, 2)


def body(net, w, p, bd, x):
    """GRL.forward between padding and crop: x float32 [B, 3, H, W] (padded, mean subtracted) -> float32 output."""
    x_first = F.conv2d(x, net.conv_first.weight, net.conv_first.bias, padding=1)
    f = features(net, w, p, bd, x_first)
    res = F.conv2d(f.to(torch.float16), w["after_w"], w["after_b"], padding=1).float() + x_first
    return x + F.conv2d(res, net.conv_last.weight, net.conv_last.bias, padding=1)
