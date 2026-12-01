"""dbisf-VDTR: the same network on channels-last maps (b, h, w, c) instead of (b, c, h, w), so that the window
partitions, the LayerNorms and the linear layers work on the channel dimension without a transpose; the module weights
are the ones of dbis (nothing is renamed or stored twice). What differs from dbis, apart from float rounding:
  - attention with F.scaled_dot_product_attention on the in_proj / out_proj weights of nn.MultiheadAttention
    (the same function: q k^T / sqrt(d), softmax, v; packed q k v for self-attention);
  - the multi-scale fusion of the U-Net (bilinear upsampling of the 1/16 and 1/8 maps, concat, 1x1 conv) as the 1x1
    conv's share applied first on the small maps and upsampled after (both linear, bilinear weights sum to 1); the
    resize of the 1/4 map to its own size is the identity and is skipped;
  - the last two layers (1x1 conv 256 -> 1024, pixel shuffle, 1x1 conv 256 -> 3) folded into one 1x1 conv 256 -> 12
    followed by the pixel shuffle: the 256-channel full-resolution map is never formed;
  - position tables built once (fast_setup), not per call.
The per-frame encoder (encode) and the fusion + reconstruction (decode) are separate functions, so that a frame is
encoded once and its features reused by the five windows it belongs to (net.py)."""
import os

import torch
import torch.nn.functional as F

from . import wattn as WA

USE_WATTN = os.environ.get("DBISF_VDTR_WATTN", "1") == "1"     # windowed attention kernel (wattn.py) in float16


def mha(attn, q_in, kv_in=None):
    """nn.MultiheadAttention(q, kv, kv) on batch-first tokens (N, L, C) with SDPA."""
    N, Lq, C = q_in.shape
    h = attn.num_heads
    d = C // h
    W, B = attn.in_proj_weight, attn.in_proj_bias
    if kv_in is None:
        qkv = F.linear(q_in, W, B)
        if USE_WATTN and WA.usable(Lq, C, h, qkv.dtype, qkv.device):
            o = WA.wattn(qkv.reshape(N * Lq, 3 * C), Lq, h).view(N, Lq, C)
            return F.linear(o, attn.out_proj.weight, attn.out_proj.bias)
        if USE_WATTN and WA.full_usable(C, h, qkv.dtype, qkv.device):
            f = qkv.reshape(N * Lq, 3 * C)
            o = WA.wfull(f[:, :C], f[:, C:2 * C], f[:, 2 * C:], Lq, Lq, h).view(N, Lq, C)
            return F.linear(o, attn.out_proj.weight, attn.out_proj.bias)
        q, k, v = qkv.view(N, Lq, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        Lk = kv_in.shape[1]
        q = F.linear(q_in, W[:C], B[:C])
        kv = F.linear(kv_in, W[C:], B[C:])
        if USE_WATTN and WA.full_usable(C, h, q.dtype, q.device):
            f = kv.reshape(N * Lk, 2 * C)
            o = WA.wfull(q.reshape(N * Lq, C), f[:, :C], f[:, C:], Lq, Lk, h).view(N, Lq, C)
            return F.linear(o, attn.out_proj.weight, attn.out_proj.bias)
        q = q.view(N, Lq, h, d).transpose(1, 2)
        k, v = kv.view(N, Lk, 2, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    o = F.scaled_dot_product_attention(q, k, v)
    return F.linear(o.transpose(1, 2).reshape(N, Lq, C), attn.out_proj.weight, attn.out_proj.bias)


def local_attn(m, x):
    """LocalAttnLayer on (b, H, W, c): roll, zero pad to p, p x p windows (+ position), attention, FFN, back."""
    b, H, W, c = x.shape
    p, s = m.patch_size, m.shift_size
    if s > 0:
        x = torch.roll(x, shifts=(s, s), dims=(1, 2))
    ph, pw = (-H) % p, (-W) % p
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = (H + ph) // p, (W + pw) // p
    xp = x.reshape(b, hp, p, wp, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b * hp * wp, p * p, c) + m._fpos
    y = mha(m.attn, m.norm1(xp)) + xp
    y = y + m.ffn(m.norm2(y))
    y = y.view(b, hp, wp, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp * p, wp * p, c)
    if ph or pw:
        y = y[:, :H, :W]
    if s > 0:
        y = torch.roll(y, shifts=(-s, -s), dims=(1, 2))
    return y


def s2d_linear(conv, x, p):
    """SpaceToDepth(p) + 1x1 conv on (b, H, W, c): channel order (p1 p2 c) as the authors' einops."""
    b, H, W, c = x.shape
    x = x.reshape(b, H // p, p, W // p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, H // p, W // p, p * p * c)
    return F.linear(x, conv.weight.flatten(1), conv.bias)


def linear_d2s(conv, x, p):
    """1x1 conv + DepthToSpace(p) (channel order (p1 p2 c)) on (b, h, w, c)."""
    y = F.linear(x, conv.weight.flatten(1), conv.bias)
    b, h, w, C = y.shape
    c = C // (p * p)
    return y.view(b, h, w, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h * p, w * p, c)


def pixel_shuffle(y, r=2):
    """nn.PixelShuffle(r) on (b, h, w, c*r*r) (channel order (c p1 p2)) -> (b, h*r, w*r, c)."""
    b, h, w, C = y.shape
    c = C // (r * r)
    return y.view(b, h, w, c, r, r).permute(0, 1, 4, 2, 5, 3).reshape(b, h * r, w * r, c)


def _up(z, size):
    return F.interpolate(z.permute(0, 3, 1, 2), size, mode="bilinear").permute(0, 2, 3, 1)


def trans_unet(m, x):
    enc = []
    for i, st in enumerate(m.encoder_stages):
        z = x if i == 0 else enc[-1]
        if st.down_times > 1:
            z = s2d_linear(st.downsample.downsample[1], z, st.down_times)
        for layer in st.attn_layers:
            z = local_attn(layer, z)
        enc.append(z)
    dec = [enc[-1]]
    for i, st in enumerate(m.decoder_stages):
        f = linear_d2s(st.upsample.upsample[0], dec[-1], st.upsample.upsample[1].p) + enc[-i - 2]
        for layer in st.attn_layers:
            f = local_attn(layer, f)
        dec.append(f)
    if not m.ms_fuse:
        return dec[-1]
    size = x.shape[1:3]
    Wf, c = m._fms_w, x.shape[-1]
    out = F.linear(dec[-1], Wf[:, (len(dec) - 1) * c:], m.ms_fusion_linear.bias)
    if tuple(dec[-1].shape[1:3]) != tuple(size):
        out = _up(out, size)
    for j in range(len(dec) - 1):
        out = out + _up(F.linear(dec[j], Wf[:, j * c:(j + 1) * c]), size)
    return out


def temporal(m, x, ref=None):
    """TemporalTransformer on (b, n, h, w, c); ref = the frame whose tokens query (output (b, h, w, c)), None = all."""
    b, n, H, W, c = x.shape
    p, s = m.patch_size, m.shift_size
    if s > 0:
        x = torch.roll(x, shifts=(s, s), dims=(2, 3))
    ph, pw = (-H) % p, (-W) % p
    if ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
    hp, wp = (H + ph) // p, (W + pw) // p
    xp = x.reshape(b, n, hp, p, wp, p, c).permute(0, 2, 4, 1, 3, 5, 6).reshape(b * hp * wp, n * p * p, c)
    xn = m.norm1(xp) + m._fpos
    if ref is None:
        y = mha(m.attn, xn) + xp
    else:
        sl = slice(ref * p * p, (ref + 1) * p * p)
        y = mha(m.attn, xn[:, sl], xn) + xp[:, sl]
    y = y + m.ffn(m.norm2(y))
    if ref is None:
        y = y.view(b, hp, wp, n, p, p, c).permute(0, 3, 1, 4, 2, 5, 6).reshape(b, n, hp * p, wp * p, c)[:, :, :H, :W]
        return torch.roll(y, shifts=(-s, -s), dims=(2, 3)) if s > 0 else y
    y = y.view(b, hp, wp, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp * p, wp * p, c)[:, :H, :W]
    return torch.roll(y, shifts=(-s, -s), dims=(1, 2)) if s > 0 else y


@torch.no_grad()
def setup(net):
    """Position tables and folded weights (plain attributes, not in the state dict), on the weights' device."""
    from .local_transformer import LocalAttnLayer
    from .temporal_transformer import TemporalTransformer
    for mod in net.modules():
        if isinstance(mod, (LocalAttnLayer, TemporalTransformer)):
            mod._fpos = mod.get_learnable_pos().squeeze(1).detach().clone()
    tu = net.feature_encoder
    if tu.ms_fuse:
        tu._fms_w = tu.ms_fusion_linear.weight.detach().flatten(1).clone()
    W2 = net.upsample[2].weight.detach().flatten(1).double()          # (4c, c): rows c*4 + k
    b2 = net.upsample[2].bias.detach().double()
    Wo = net.out_proj[0].weight.detach().flatten(1).double()          # (3, c)
    bo = net.out_proj[0].bias.detach().double()
    c = Wo.shape[1]
    net._fw_out = torch.einsum("oc,cki->oki", Wo, W2.view(c, 4, -1)).reshape(-1, W2.shape[1]).float()
    net._fb_out = (torch.einsum("oc,ck->ok", Wo, b2.view(c, 4)) + bo[:, None]).reshape(-1).float()


def encode(net, x):
    """Frames (n, 3, H, W) -> features (n, H/4, W/4, c) (the per-frame encoder: patch embedding + U-Net)."""
    x = x.permute(0, 2, 3, 1)
    return trans_unet(net.feature_encoder, s2d_linear(net.img2feats.downsample[1], x, net.down_times))


def decode(net, feats, centre):
    """Features of a window (b, n, h, w, c) and its centre frame (b, 3, H, W) -> the restored centre frame (float32)."""
    tf = net.temporal_fusion
    n = feats.shape[1]
    if tf.two_layer:
        feats = temporal(tf.temp_transformer2, feats)
    y = temporal(tf.temp_transformer, feats, n // 2)
    for layer in net.reconstructor[0].attn_layers:
        y = local_attn(layer, y)
    y = pixel_shuffle(F.linear(y, net.upsample[0].weight.flatten(1), net.upsample[0].bias))
    z = F.linear(y, net._fw_out, net._fb_out)                           # (b, H/2, W/2, 12): channels o*4 + i*2 + j
    b, h, w, _ = z.shape
    z = z.view(b, h, w, 3, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, 2 * h, 2 * w)
    return z.float() + centre
