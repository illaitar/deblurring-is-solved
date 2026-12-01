"""dbisf head of ESTRNN: GSA fusion + Reconstructor folded into one transposed conv with per-window weights.

Everything after GSA's channel weights is linear: F_p (two 1x1 convs, no activation between), the scaling by the
weights w_i, condense (1x1), the fusion conv (1x1) and the first transposed conv of the Reconstructor. Only w_i
depends on the frames, and only through the spatial means of the five cell outputs. So, per output frame:

  1. w_i = F_f([mean(ref), mean(h_i)]) for the four neighbours (an MLP on 160 numbers, in float32);
  2. the weights of one ConvTranspose2d(408 -> 32, 3x3, stride 2) are composed from w_i and constant products of the
     authors' weights (U_g = condense^T fusion_g^T T, T = the transposed conv's weights): a few small matrix products;
  3. that transposed conv runs on cat(h_{t-2}, .., h_{t+2}, ones, 7 zeros): the channel of ones carries the biases
     of F_p, condense and fusion, which a transposed conv spreads unevenly at the last row and column (the same
     conv of a constant map, so exact); the zeros make the channels a multiple of 8;
  4. the second transposed conv and the 5x5 output conv as the authors (output channels flipped for BGR models;
     in channels_last padded to 8 output channels and sliced).

The same function as the authors' head up to float rounding; per 720p output frame 6.6 instead of 44 GMAC
(the 5 x 80-channel concat at 1/4 resolution is read once, by the transposed conv)."""
import torch
import torch.nn.functional as F


def head_consts(net):
    """Constant tensors of the folded head from the network's weights (float64 products, stored in float32)."""
    f, rec = net.fusion, net.recons.model
    d = torch.float64
    c = f.condense.weight.shape[0]                                  # 5 * n_features = 80 (channels of a cell output)
    wp1, bp1 = f.F_p[0].weight[:, :, 0, 0].to(d), f.F_p[0].bias.to(d)
    wp2, bp2 = f.F_p[1].weight[:, :, 0, 0].to(d), f.F_p[1].bias.to(d)
    wp, bp = wp2 @ wp1, wp2 @ bp1 + bp2                              # F_p as one 1x1 conv (2c -> 2c)
    wc, bc = f.condense.weight[:, :, 0, 0].to(d), f.condense.bias.to(d)     # (c, 2c)
    wf, bf = f.fusion.weight[:, :, 0, 0].to(d), f.fusion.bias.to(d)         # (5c, 5c)
    wt = rec[0].weight.to(d)                                        # ConvTranspose2d weight (5c in, 2nf out, 3, 3)
    n_in, n_out = wt.shape[:2]
    t = wt.reshape(n_in, -1)                                        # (5c, n_out * 9)
    v = (wf.t() @ t).view(-1, c, t.shape[1])                        # fusion folded in: one block per fusion input group
    ng = v.shape[0] - 1                                             # neighbours (groups 0 .. ng-1), the ref is the last
    u = torch.einsum("kn,gkj->gnj", wc, v[:ng])                     # condense folded in: (ng, 2c, n_out*9)
    const0 = bf @ t + torch.einsum("k,gkj->j", bc, v[:ng])
    g = lambda x: x.float().contiguous()  # noqa: E731
    return {"u": g(u), "wa": g(wp[:, :c]), "wb": g(wp[:, c:]), "bp": g(bp), "vref": g(v[ng]), "const0": g(const0),
            "bt": g(rec[0].bias), "n_out": n_out}


def head_weight(k, fc, mus, center):
    """The transposed conv's weights (5c + 1, n_out, 3, 3) in float32 for one window. mus: the spatial means
    (1, c) of the window's cell outputs in time order, fc: GSA's F_f."""
    ref = mus[center]
    nb = [m for i, m in enumerate(mus) if i != center]
    w = fc(torch.cat([torch.cat([ref, m], 1) for m in nb], 0))     # (ng, 2c): GSA's channel weights
    dd = w[:, :, None] * k["u"]                                     # (ng, 2c, n_out*9)
    r = torch.einsum("nk,gnj->kj", k["wa"], dd) + k["vref"]          # weights of the reference frame
    hh = torch.einsum("nk,gnj->gkj", k["wb"], dd)                   # weights of each neighbour
    cst = torch.einsum("n,gnj->j", k["bp"], dd) + k["const0"]
    rows = list(hh[:center].unbind(0)) + [r] + list(hh[center:].unbind(0)) + [cst[None], cst.new_zeros(PAD, cst.shape[0])]
    return torch.cat(rows, 0).view(-1, k["n_out"], 3, 3)


PAD = 7   # zero channels after the ones channel: 5 * 80 + 8 input channels, a multiple of 8 (no padding kernel in cuDNN)


def fast_head(net, k, hs, mus):
    """hs: the 2 + 1 + 2 cell outputs (1, c, h, w), mus: their means (1, c) in float32 -> output frame (1, 3, 4h, 4w)
    in the network's output space (BGR flipped back, + 0.5 not yet added)."""
    with torch.autocast(hs[0].device.type, enabled=False):
        wgt = head_weight(k, net.fusion.F_f, [m.float() for m in mus], net.past)
    one = hs[0][:, :1 + PAD]
    z = torch.cat(list(hs) + [torch.cat([torch.ones_like(one[:, :1]), torch.zeros_like(one[:, 1:])], 1)], 1)
    y = F.conv_transpose2d(z, wgt.to(z.dtype), k["bt"].to(z.dtype), stride=2, padding=1, output_padding=1)
    rec = net.recons.model
    y = rec[1](y)
    w5, b5 = rec[2].weight, rec[2].bias
    if net.bgr:
        w5, b5 = w5.flip(0), b5.flip(0)
    if y.is_contiguous(memory_format=torch.channels_last):    # 8 output channels, 5 of them zero: no cuDNN transform
        w5 = torch.cat([w5, w5.new_zeros(5, *w5.shape[1:])]).contiguous(memory_format=torch.channels_last)
        b5 = torch.cat([b5, b5.new_zeros(5)])
        return F.conv2d(y, w5, b5, padding=2)[:, :3]
    return F.conv2d(y, w5, b5, padding=2)
