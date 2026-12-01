"""dbisf-XYScanNet: the forward pass of XYScanNet on channels-last token maps [B, H, W, C], with the modules (and so
the weights and state dict) of dbis. Inference only.

- 1x1 convs are matrix products on the last dimension (F.linear); 3x3 and depthwise convs, the bilinear and nearest
  resizes run on the [B, C, H, W] view of the token map (channels_last memory, no copy).
- LayerNorm over the last dimension (F.layer_norm: the authors' formula, biased variance, eps 1e-5).
- conv_input of the VSSMs as two products, one per half, so both halves are contiguous token maps.
- Intra_VSSM: the Mamba layer runs on the token map itself, along W for the row scans and along H for the column scans:
  in_proj / x_proj / dt_proj per token, the causal conv1d as four shifted products along the scan axis, and the scan in
  our Triton kernel (blocks/scan_triton.py), which reads the sequences with strides. No permuted copies of the map.
- Inter_VSSM: row and column means as mean() of the token map, the scans of these short sequences on [B, L, C].
- CLFF: the 1x1 convs of the other two levels before their nearest resize (exact: both act per pixel); the two KL
  means as per-channel sums then a sum, in float32 (F.kl_div with log_target=True, mean reduction).
"""
import torch
import torch.nn.functional as F

from .scan_triton import mamba_inner_op


def lin(conv, t, w=None):
    """A 1x1 conv on a token map (w: a slice of the conv's output channels)."""
    return F.linear(t, conv.weight[:, :, 0, 0] if w is None else w, conv.bias)


def nchw(f, t):
    """f on the [B, C, H, W] view of a token map; the result back as a token map."""
    return f(t.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


def ln(m, t):
    return F.layer_norm(t, (t.shape[-1],), m.body.weight, m.body.bias, 1e-5)


def mamba(m, h, axis):
    """Mamba m along `axis` of h: a token map [B, H, W, c] (axis 1 or 2) or a batch of sequences [B, L, c] (axis 1)."""
    d, k, r = m.d_inner, m.d_conv, m.dt_rank
    xz = F.linear(h, m.in_proj.weight)
    x = xz[..., :d]
    L = x.shape[axis]
    w = m.conv1d.weight[:, 0, :]
    pad = [0, 0] * (x.dim() - 1 - axis) + [k - 1, 0]
    xp = F.pad(x, pad)
    xc = m.conv1d.bias + sum(xp.narrow(axis, i, L) * w[:, i] for i in range(k))
    u = F.silu(xc).to(xz.dtype)
    x_dbl = F.linear(u, m.x_proj.weight)
    dt = F.linear(x_dbl[..., :r], m.dt_proj.weight)
    y = mamba_inner_op(xz, x_dbl, u, dt, w, m.conv1d.bias, m.dt_proj.weight, -torch.exp(m.A_log.float()), m.D,
                       m.dt_proj.bias, axis)
    return F.linear(y, m.out_proj.weight)


def _split_in(m, x):
    c2 = m.conv_input.weight.shape[0] // 2
    wi = m.conv_input.weight[:, :, 0, 0]
    return F.linear(x, wi[:c2]), F.linear(x, wi[c2:])


def intra(m, t):
    x, x_ = nchw(m.dwconv, lin(m.proj_in, t)).chunk(2, dim=-1)
    xh, xv = _split_in(m, x)
    core = lin(m.fuse_out, torch.cat((mamba(m.mamba, xh, 2), mamba(m.mamba, xv, 1)), dim=-1))
    return lin(m.proj_out, F.silu(x_) * core)


def inter(m, t):
    x, x_ = nchw(m.dwconv, lin(m.proj_in, t)).chunk(2, dim=-1)
    xh, xv = _split_in(m, x)
    sh = mamba(m.mamba, xh.mean(2), 1)                         # rows: [B, H, c]
    sv = mamba(m.mamba, xv.mean(1), 1)                         # columns: [B, W, c]
    fh = xh * torch.sigmoid(sh)[:, :, None, :]
    fv = xv * torch.sigmoid(sv)[:, None, :, :]
    core = lin(m.fuse_out, torch.cat((fh, fv), dim=-1))
    return lin(m.proj_out, F.silu(x_) * core)


DW_SHIFT = False        # GDFN's depthwise 3x3 + gate as shifted products under torch.compile (one fused kernel)


def _dw_shift(conv, t):
    """Depthwise 3x3 conv (zero padding 1) of a token map as nine shifted products."""
    h, w = t.shape[1:3]
    k = conv.weight[:, 0]
    tp = F.pad(t, (0, 0, 1, 1, 1, 1))
    return sum(tp[:, i:i + h, j:j + w, :] * k[:, i, j] for i in range(3) for j in range(3))


def gdfn(m, t):
    t = lin(m.project_in, t)
    t = _dw_shift(m.dwconv, t) if DW_SHIFT and torch.compiler.is_compiling() else nchw(m.dwconv, t)
    x1, x2 = t.chunk(2, dim=-1)
    return lin(m.project_out, F.silu(x1) * x2)


def block(b, t):
    if b.ssm:
        t = t + intra(b.intra, ln(b.norm1_ssm, t))
    t = t + gdfn(b.ffn1, ln(b.norm1_ffn, t))
    if b.ssm:
        t = t + inter(b.inter, ln(b.norm2_ssm, t))
    return t + gdfn(b.ffn2, ln(b.norm2_ffn, t))


def level(seq, t):
    for b in seq:
        t = block(b, t)
    return t


def _kl_mean(s, t):
    v = torch.exp(t) * (t - s)
    return v.flatten(1, 2).sum(1).sum() / v.numel()


def clff(m, x, n1_, n2_):
    """n1_, n2_: the other two levels already through conv_n1 / conv_n2 and resized to this level."""
    x_ = lin(m.conv, x)
    t = F.logsigmoid(x_.float())
    g1 = torch.sigmoid(_kl_mean(F.logsigmoid(n1_.float()), t)).to(n1_.dtype)
    g2 = torch.sigmoid(_kl_mean(F.logsigmoid(n2_.float()), t)).to(n2_.dtype)
    return lin(m.fuse_out1, torch.cat((x_, g1 * n1_ + g2 * n2_), dim=-1))


def forward(net, x):
    """The network's forward (x [B, 3, H, W] in [0, 1]) on token maps."""
    h, w = x.shape[-2:]
    inp = net.prep(x).contiguous(memory_format=torch.channels_last)
    e1 = level(net.encoder_level1, nchw(net.patch_embed.proj, inp.permute(0, 2, 3, 1)))
    e2 = level(net.encoder_level2, nchw(net.down1_2.body, e1))
    e3 = level(net.encoder_level3, nchw(net.down2_3.body, e2))
    # CLFF's 1x1 convs of the other levels run before the nearest resize (both are per pixel, so they commute):
    # conv_n2 of level 1 on the 1/4 map instead of 576 channels upsampled to full resolution
    up = lambda t: nchw(lambda v: F.interpolate(v, scale_factor=2), t)          # noqa: E731
    c1, c2 = net.clff_level1, net.clff_level2
    n1_2 = lin(c2.conv_n1, nchw(lambda v: F.interpolate(v, scale_factor=0.5), e1))
    n2_2 = up(lin(c2.conv_n2, e3))
    n1_1 = up(lin(c1.conv_n1, e2))
    n2_1 = up(up(lin(c1.conv_n2, e3)))
    e1 = clff(c1, e1, n1_1, n2_1)
    e2 = clff(c2, e2, n1_2, n2_2)
    d3 = level(net.decoder_level3, e3)
    d2 = level(net.decoder_level2, lin(net.reduce_chan_level2, torch.cat((nchw(net.up3_2.body, d3), e2), dim=-1)))
    d1 = level(net.decoder_level1, lin(net.reduce_chan_level1, torch.cat((nchw(net.up2_1.body, d2), e1), dim=-1)))
    y = net.output(d1.permute(0, 3, 1, 2)) + inp
    return y[..., :h, :w] + 0.5
