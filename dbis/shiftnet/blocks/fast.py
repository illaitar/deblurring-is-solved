"""dbisf of Shift-Net+ (ShiftNetPlus(fast=True)): the gated blocks of the temporal U-Net folded (FastGated) and the
temporal U-Net run only on the frames the requested outputs depend on (cone, shift_in).

Folding (exact up to float rounding): the layer norm's scale and shift go into the first 1x1 conv (a bias appears), the
re-parameterisable depthwise 3x3 + identity (RepConv2) becomes one depthwise 3x3, the grouped 5x5 + grouped 3x3 +
identity (RepConv) one grouped 5x5, and beta goes into the last 1x1 conv.

Cone: every level of a grouped-shift block mixes a frame with its previous frame (forward levels) or its next frame
(reverse levels), the first (last) frame of the window keeping its own channels. Going back from the frames whose
outputs are wanted, each level needs one more frame on one side; the levels are computed on those frames only, with
the window's own edge rule where a range touches the window's ends. The outputs are those of the whole-window forward.
"""
import torch
import torch.nn as nn

from .layers import CAB2
from .shift import spatial_shift


def _conv(src, weight, bias):
    c = nn.Conv2d(src.in_channels, src.out_channels, src.kernel_size, stride=src.stride, padding=src.padding,
                  groups=src.groups, bias=bias is not None)
    c.weight = nn.Parameter(weight.detach().clone().contiguous(), requires_grad=False)
    if bias is not None:
        c.bias = nn.Parameter(bias.detach().clone().contiguous(), requires_grad=False)
    return c


def _add(a, b):
    if a is None:
        return b
    return a if b is None else a + b


class FastGated(nn.Module):
    """CAB1 / CAB2 of layers.py, folded. forward(x) is theirs."""

    def __init__(self, m):
        super().__init__()
        body = m.body
        self.two = isinstance(m, CAB2)
        self.n_feat = body[7].out_channels
        self.eps = m.norm.eps
        if self.two:
            self.conv1 = _conv(m.conv1, m.conv1.weight, m.conv1.bias)
        c0 = body[0]
        w0 = c0.weight.detach().double()
        lw, lb = m.norm.weight.detach().double(), m.norm.bias.detach().double()
        b0 = w0[:, :, 0, 0] @ lb
        if c0.bias is not None:
            b0 = b0 + c0.bias.detach().double()
        self.c0 = _conv(c0, (w0 * lw.view(1, -1, 1, 1)).float(), b0.float())
        dw = body[1].conv_2
        wd = dw.weight.detach().clone()
        wd[:, 0, 1, 1] += 1
        self.dw = _conv(dw, wd, dw.bias)
        r = body[3]
        wg = r.conv_1.weight.detach().clone()
        k1, k2 = r.conv_1.kernel_size[0], r.conv_2.kernel_size[0]
        o = (k1 - k2) // 2
        wg[:, :, o:o + k2, o:o + k2] += r.conv_2.weight.detach()
        per = wg.shape[1]
        idx = torch.arange(wg.shape[0], device=wg.device)
        wg[idx, idx % per, k1 // 2, k1 // 2] += 1
        self.g5 = _conv(r.conv_1, wg, _add(r.conv_1.bias, r.conv_2.bias))
        self.c1 = _conv(body[4], body[4].weight, body[4].bias)
        ca = body[6].conv_du
        self.ca1 = _conv(ca[0], ca[0].weight, ca[0].bias)
        self.ca2 = _conv(ca[2], ca[2].weight, ca[2].bias)
        beta = m.beta.detach().reshape(-1)
        c2 = body[7]
        self.c2 = _conv(c2, c2.weight.detach() * beta.view(-1, 1, 1, 1), None if c2.bias is None else c2.bias * beta)

    def forward(self, x):
        n = self.n_feat
        if self.two:
            sc = x[:, :n]
            z = torch.cat((sc, self.conv1(x[:, n:])), dim=1)
        else:
            sc = z = x
        zf = z.float()
        mu = zf.mean(1, keepdim=True)
        d = zf - mu
        z = (d * torch.rsqrt(d.pow(2).mean(1, keepdim=True) + self.eps)).to(x.dtype)
        a, b = self.dw(self.c0(z)).chunk(2, dim=1)
        a, b = self.c1(self.g5(a * b)).chunk(2, dim=1)
        y = a * torch.sigmoid(b)
        s = torch.sigmoid(self.ca2(torch.relu(self.ca1(y.mean((2, 3), keepdim=True)))))
        return sc + self.c2(y * s)


def fold_gated(net):
    """Replace every CAB1 / CAB2 of the temporal U-Net (net.stage1) by FastGated, in place."""
    for blk in DEC:
        m = getattr(net.stage1, blk)
        for name in LEVEL_NAMES:
            pair = getattr(m, name)
            pair[0], pair[1] = FastGated(pair[0]), FastGated(pair[1])
    return net


DEC = ("decoder_level3", "decoder_level3_1", "decoder_level2", "decoder_level2_1", "decoder_level1", "decoder_level1_1",
       "decoder_level1_2")
LEVEL_NAMES = ["encoder_level1"] + [f"encoder_level1_{i}" for i in range(1, 8)]
OPS = ([(b, i) for b in DEC[:2] for i in range(8)] + [("up32", None)] + [(b, i) for b in DEC[2:4] for i in range(8)]
       + [("up21", None)] + [(b, i) for b in DEC[4:] for i in range(8)])


def cone(t, lo, hi):
    """Frames each op of the temporal decoder must produce so that the last one gives frames lo..hi of a t-frame
    window: (input range of the first op, [output range of every op of OPS])."""
    need, outs = (lo, hi), []
    for blk, i in reversed(OPS):
        outs.append(need)
        if i is not None:
            if i % 2 == 0:                                      # forward level: frame b mixes b - 1 into b
                need = (max(need[0] - 1, 0), need[1])
            else:                                               # reverse level: b + 1 into b
                need = (need[0], min(need[1] + 1, t - 1))
    return need, outs[::-1]


def shift_in(x, c, lo, hi, t, reverse, number):
    """The authors' channel_shift for output frames lo..hi of a t-frame window, from x = frames c, c+1, ... of the
    window (absolute indices)."""
    h = x.shape[1] // 2
    parts = []
    if not reverse:
        if lo == 0:
            parts.append(x[0 - c:1 - c])
        a = max(lo, 1)
        if a <= hi:
            parts.append(torch.cat((x[a - 1 - c:hi - c, h:], x[a - c:hi + 1 - c, :h]), dim=1))
        y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        hw = y[:, :8 * number]
    else:
        b = min(hi, t - 2)
        if lo <= b:
            parts.append(torch.cat((x[lo - c:b + 1 - c, h:], x[lo + 1 - c:b + 2 - c, :h]), dim=1))
        if hi == t - 1:
            parts.append(x[t - 1 - c:t - c])
        y = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        hw = y[:, -8 * number:]
    return torch.cat((y, spatial_shift(hw, number)), dim=1)


def temporal(s1, enc33, sk2, sk1, lo, hi):
    """The decoder of the temporal U-Net (Encoder2) for frames lo..hi of the window: enc33 / sk2 / sk1 = encoder
    features at 1/8 and skip_attn2 / skip_attn1 features of every window frame (per-frame parts, see
    ShiftNetPlus.fast_frame). Returns dec11 of frames lo..hi."""
    t = enc33.shape[0]
    (i0, i1), outs = cone(t, lo, hi)
    x, c = enc33[i0:i1 + 1], i0
    for (blk, i), (o0, o1) in zip(OPS, outs):
        if i is None:
            sk = sk2 if blk == "up32" else sk1
            x = getattr(s1, blk)(x[o0 - c:o1 + 1 - c], sk[o0:o1 + 1])
        else:
            m = getattr(s1, blk)
            x = getattr(m, LEVEL_NAMES[i])(shift_in(x, c, o0, o1, t, i % 2 == 1, m.number))
        c = o0
    return x
