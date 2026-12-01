"""dbisf-EAMamba: the same network on token-major tensors (B, H, W, C), with folded layers and the chunked Triton scan.

Exact algebra (only float rounding changes):
  * norm1 (WithBias LayerNorm) folded into in_proj, norm2 into the FFN's project_in (weight * gamma, bias W beta)
  * x_proj and dt_proj of the 8 directions as one linear layer: per direction k, dt = (dt_proj_k x_proj_k[:r]) x, B and
    C = x_proj_k[r:] x; the directions are block-diagonal blocks of one dense (k (d/k + 2n), d) matrix, computed in the
    image's pixel order (a per-token linear map commutes with the scan reordering)
  * the scan reordering and its inverse are index tables read inside the scan kernels (blocks/fastscan.py): no
    reordered copies, flips, transposes or gathers of the features
  * 1x1 convs as linear layers on tokens, no b (h w) c transposes around the LayerNorms
The folded weights are non-persistent buffers made from the loaded parameters (fast_setup, also run after every
load_state_dict): the state dict and the weight file stay those of dbis-EAMamba.
"""
import torch
import torch.nn.functional as F

from .blocks.fastscan import LOG2E, perm_table, scan_op


def _reg(mod, name, t):
    mod.register_buffer(name, t.float().contiguous(), persistent=False)


@torch.no_grad()
def setup_block(blk):
    m = blk.mamba
    dd = torch.float64
    assert type(blk.norm1.body).__name__ == "WithBias_LayerNorm", "dbisf: only WithBias LayerNorm (the checkpoints)"
    w1, b1 = blk.norm1.body.weight.to(dd), blk.norm1.body.bias.to(dd)
    Win = m.in_proj.weight.to(dd)
    bin_ = Win @ b1 + (m.in_proj.bias.to(dd) if m.in_proj.bias is not None else 0)
    _reg(blk, "f_in_w", Win * w1[None])
    _reg(blk, "f_in_b", bin_)
    k, n, di, r = m.scan_count, m.d_state, m.d_inner, m.dt_rank
    hd = di // k
    Wp = torch.zeros(k * (hd + 2 * n), di, dtype=dd, device=Win.device)
    for g in range(k):
        xw = m.x_proj_weight[g].to(dd)                               # (r + 2n, hd)
        o, cs = g * (hd + 2 * n), slice(g * hd, (g + 1) * hd)
        Wp[o:o + hd, cs] = m.dt_projs_weight[g].to(dd) @ xw[:r]
        Wp[o + hd:o + hd + 2 * n, cs] = xw[r:]
    _reg(blk, "f_pj_w", Wp)
    _reg(blk, "f_A2", -torch.exp(m.A_logs.to(dd)).view(di, n) * LOG2E)
    _reg(blk, "f_D", m.Ds.to(dd).view(-1))
    _reg(blk, "f_dtb", m.dt_projs_bias.to(dd).reshape(-1))
    w2, b2 = blk.norm2.body.weight.to(dd), blk.norm2.body.bias.to(dd)
    W1 = blk.ffn.project_in.weight[:, :, 0, 0].to(dd)
    b = W1 @ b2 + (blk.ffn.project_in.bias.to(dd) if blk.ffn.project_in.bias is not None else 0)
    _reg(blk, "f_f1_w", W1 * w2[None])
    _reg(blk, "f_f1_b", b)
    _reg(blk, "f_f2_w", blk.ffn.project_out.weight[:, :, 0, 0])
    if blk.ffn.project_out.bias is not None:
        _reg(blk, "f_f2_b", blk.ffn.project_out.bias)
    else:
        blk.f_f2_b = None


def block_fast(blk, t, perm):
    """MambaFormerBlock on tokens t (B, H, W, C)."""
    m = blk.mamba
    B, H, W, C = t.shape
    di = m.d_inner
    xz = F.linear(F.layer_norm(t, (C,), eps=1e-5), blk.f_in_w, blk.f_in_b)
    if m.disable_z_branch:
        x, z = xz, None
    else:
        x, z = xz.split(di, -1)
    if m.conv_2d:
        x = F.conv2d(x.permute(0, 3, 1, 2), m.conv.weight, m.conv.bias, padding=m.conv.padding, groups=di)
    else:
        raise NotImplementedError("dbisf: conv_2d only (the checkpoints)")
    x = F.silu(x).permute(0, 2, 3, 1).contiguous()
    pj = F.linear(x, blk.f_pj_w)
    y = scan_op(x, pj.contiguous(), blk.f_A2, blk.f_D, blk.f_dtb, perm, m.d_state)
    y = F.layer_norm(y, (di,), m.out_norm.weight, m.out_norm.bias, m.out_norm.eps)
    if z is not None:
        y = y * F.silu(z)
    t = t + F.linear(y, m.out_proj.weight, m.out_proj.bias)
    h = F.linear(F.layer_norm(t, (C,), eps=1e-5), blk.f_f1_w, blk.f_f1_b)
    x1, x2 = h.chunk(2, -1)
    return t + F.linear(x1 * x2, blk.f_f2_w, blk.f_f2_b)


def _tok(a):
    return a.permute(0, 2, 3, 1)


def _img(t):
    return t.permute(0, 3, 1, 2)


def _run(blocks, t, perm):
    for b in blocks:
        t = block_fast(b, t, perm)
    return t


def _lin1x1(conv, t):
    return F.linear(t, conv.weight[:, :, 0, 0], conv.bias)


def forward_fast(net, inp):
    h, w = inp.shape[-2:]
    x = net.pad(inp).contiguous(memory_format=torch.channels_last)
    H, W = x.shape[-2:]
    p = [net.perm(H >> i, W >> i, x.device) for i in range(4)]
    e1 = _run(net.encoder_level1, _tok(net.patch_embed.proj(x)), p[0])
    e2 = _run(net.encoder_level2, _tok(net.down1_2(_img(e1))), p[1])
    e3 = _run(net.encoder_level3, _tok(net.down2_3(_img(e2))), p[2])
    lat = _run(net.latent, _tok(net.down3_4(_img(e3))), p[3])
    d3 = _run(net.decoder_level3, _lin1x1(net.reduce_chan_level3, torch.cat([_tok(net.up4_3(_img(lat))), e3], -1)), p[2])
    d2 = _run(net.decoder_level2, _lin1x1(net.reduce_chan_level2, torch.cat([_tok(net.up3_2(_img(d3))), e2], -1)), p[1])
    d1 = _run(net.decoder_level1, torch.cat([_tok(net.up2_1(_img(d2))), e1], -1), p[0])
    d1 = _run(net.refinement, d1, p[0])
    return (net.output(_img(d1)) + x)[..., :h, :w]


def tables(net, H, W, device):
    return perm_table(H, W, device, net.scan_transform)
