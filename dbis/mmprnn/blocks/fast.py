"""dbisf of MMP-RNN: the same function as the authors' network, rearranged for speed (built from a loaded MMPRNN).

Channel layouts (pad8): cuDNN's fast float16 NHWC kernels need channel counts that are multiples of 8; MMP-RNN's are
not (18, 27, 36, 90 = 5 x 18, the 1/4-resolution concat 36 + 36 + 18). With pad8 every feature map carries zero
channels up to the next multiple of 8 per piece (a layout: a list of (real, padded) pieces, e.g. the cell's input
[(36, 40), (36, 40), (18, 24)]); every conv's weights are scattered into the padded positions, the zero channels get
zero weights and zero biases (so they stay zero, or finite where an activation maps 0 to 0.5) and are never read by a
real channel. Exact: the same sums with zeros added.

FastRDB      a residual dense block without its growing concatenations: dense layer l convolves cat(x, a_1 .. a_{l-1});
             split by input, that is a sum of one conv per input map, so each map is convolved once for all the layers
             that read it (x: one 3x3 conv with the outputs of all layers; a_j: one conv with the outputs of the layers
             after it), the partial sums are added before each GELU, and only the 1x1 conv reads the concatenation.
fold_bn      BatchNorm (eval) of MMP-Net's DoubleConvs folded into the conv before it.
FastMMPRNN   a copy of the network's parts in one dtype and memory format:
  * the three convolutions that read the input frame (F_B0 5x5 3->18, MMP-Net's 9x9 3->16, the 9x9 skip conv 3->3)
    read it as 8 channels (frame - 0.5, then 5 zeros; the BGR order of BGR-trained weights in the weights);
  * the skip conv's output is made when the frame enters (it is needed two steps later, for its own restoration);
  * CAT fusion: the channel attention only scales the 450 input channels of the 1x1 fusion conv, and its scale depends
    only on the spatial means of the five cell outputs, which are kept per frame: one 1x1 conv whose weights are made
    per window (the attention MLP in float32), no scaled 450-channel copy;
  * the output conv padded to 8 output channels, sliced to 3 after the skip is added."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RDB, RDB_DS, RDNet


class Lay:
    """Channel layout: pieces of (real, padded) channels."""

    def __init__(self, pieces):
        self.pieces = [tuple(p) for p in pieces]

    @staticmethod
    def of(n, pad8):
        return Lay([(n, (n + 7) // 8 * 8 if pad8 else n)])

    def __add__(self, o):
        return Lay(self.pieces + o.pieces)

    def __mul__(self, k):
        return Lay(self.pieces * k)

    @property
    def real(self):
        return sum(r for r, _ in self.pieces)

    @property
    def n(self):
        return sum(p for _, p in self.pieces)

    def pos(self):
        """Padded position of every real channel."""
        out, base = [], 0
        for r, p in self.pieces:
            out += range(base, base + r)
            base += p
        return torch.tensor(out)


def _scatter(w, oi, ii, on, inn):
    z = w.new_zeros(on, inn, *w.shape[2:])
    z[oi.to(w.device)[:, None], ii.to(w.device)[None, :]] = w
    return z


def pconv(conv, lin, lout):
    """conv (Conv2d or ConvTranspose2d, not grouped) with its input in layout lin and its output in layout lout."""
    oi, ii = lout.pos(), lin.pos()
    if isinstance(conv, nn.ConvTranspose2d):
        c = nn.ConvTranspose2d(lin.n, lout.n, conv.kernel_size, conv.stride, conv.padding, conv.output_padding,
                               device=conv.weight.device)
        w = _scatter(conv.weight.transpose(0, 1), oi, ii, lout.n, lin.n).transpose(0, 1)
    else:
        c = nn.Conv2d(lin.n, lout.n, conv.kernel_size, conv.stride, conv.padding, device=conv.weight.device)
        w = _scatter(conv.weight, oi, ii, lout.n, lin.n)
    b = conv.weight.new_zeros(lout.n)
    b[oi.to(b.device)] = conv.bias
    with torch.no_grad():
        c.weight.copy_(w)
        c.bias.copy_(b)
    return c


class FastRDB(nn.Module):
    """The RDB of common.py with its input/output in layout lx and its growth maps padded (pad8), computed without
    growing concatenations (the same multiply-adds in another order)."""

    def __init__(self, rdb, lx, pad8):
        super().__init__()
        convs = [m.conv for m in rdb.dense_layers]
        cin, g, n = convs[0].in_channels, convs[0].out_channels, len(convs)
        lg = Lay.of(g, pad8)
        self.gp, self.n = lg.n, n
        self.act = rdb.dense_layers[0].act
        xi, gi = lx.pos(), lg.pos()
        p = lambda t: nn.Parameter(t.detach().clone(), requires_grad=False)  # noqa: E731
        rows = lambda ks: torch.cat([k * lg.n + gi for k in ks])  # noqa: E731
        self.wx = p(_scatter(torch.cat([c.weight[:, :cin] for c in convs], 0), rows(range(n)), xi, n * lg.n, lx.n))
        bx = convs[0].bias.new_zeros(n * lg.n)
        bx[rows(range(n)).to(bx.device)] = torch.cat([c.bias for c in convs])
        self.bx = p(bx)
        self.wa = nn.ParameterList(
            p(_scatter(torch.cat([convs[k].weight[:, cin + j * g:cin + (j + 1) * g] for k in range(j + 1, n)], 0),
                       rows(range(n - j - 1)), gi, (n - j - 1) * lg.n, lg.n)) for j in range(n - 1))
        self.conv1x1 = pconv(rdb.conv1x1, lx + lg * n, lx)

    def forward(self, x):
        acc = list(F.conv2d(x, self.wx, self.bx, padding=1).split(self.gp, 1))
        feats = [x]
        for j in range(self.n):
            a = self.act(acc[j])
            feats.append(a)
            if j < self.n - 1:
                for k, part in enumerate(F.conv2d(a, self.wa[j], padding=1).split(self.gp, 1)):
                    acc[j + 1 + k] = acc[j + 1 + k] + part
        return self.conv1x1(torch.cat(feats, 1)) + x


class FastRDNet(nn.Module):
    def __init__(self, net, lx, lout, pad8):
        super().__init__()
        self.RDBs = nn.ModuleList(FastRDB(b, lx, pad8) for b in net.RDBs)
        self.conv1x1 = pconv(net.conv1x1, lx * len(net.RDBs), lout)
        self.conv3x3 = pconv(net.conv3x3, lout, lout)

    def forward(self, x):
        out, h = [], x
        for blk in self.RDBs:
            h = blk(h)
            out.append(h)
        return self.conv3x3(self.conv1x1(torch.cat(out, 1)))


class FastRDB_DS(nn.Module):  # noqa: N801
    def __init__(self, m, lx, lout, pad8):
        super().__init__()
        self.rdb = FastRDB(m.rdb, lx, pad8)
        self.down_sampling = pconv(m.down_sampling, lx, lout)

    def forward(self, x):
        return self.down_sampling(self.rdb(x))


def fold_bn(module):
    """Every Conv2d followed by an eval BatchNorm2d inside a Sequential of `module`: the BN folded into the conv (float64
    products), the BN replaced by Identity. In place; returns module."""
    for child in module.modules():
        if not isinstance(child, nn.Sequential):
            continue
        mods = list(child)
        for i in range(len(mods) - 1):
            c, bn = mods[i], mods[i + 1]
            if isinstance(c, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                d = torch.float64
                sc = bn.weight.to(d) / torch.sqrt(bn.running_var.to(d) + bn.eps)
                b = c.bias.to(d) if c.bias is not None else torch.zeros_like(sc)
                nc = nn.Conv2d(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, bias=True,
                               device=c.weight.device)
                with torch.no_grad():
                    nc.weight.copy_((c.weight.to(d) * sc[:, None, None, None]).float())
                    nc.bias.copy_(((b - bn.running_mean.to(d)) * sc + bn.bias.to(d)).float())
                child[i], child[i + 1] = nc, nn.Identity()
    return module


def _conv8(conv, lout, bgr):
    """conv (3 input channels) reading the 8-channel input (RGB order of the frame, 5 zero channels)."""
    w = conv.weight.flip(1) if bgr else conv.weight
    c = nn.Conv2d(3, w.shape[0], conv.kernel_size, 1, conv.padding, device=w.device)
    with torch.no_grad():
        c.weight.copy_(w)
        c.bias.copy_(conv.bias)
    return pconv(c, Lay([(3, 8)]), lout)


class FastMMPRNN(nn.Module):
    """The parts of an MMPRNN for the fast step, in one dtype (float32 or float16) and memory format."""

    def __init__(self, net, dtype, channels_last, pad8=True):
        super().__init__()
        cell, nf = net.cell, net.n_feats
        pf = pad8 is True                                    # pad8 "low": full-resolution maps not padded
        pad8 = bool(pad8)
        L = lambda n: Lay.of(n, pad8)  # noqa: E731
        Lf = lambda n: Lay.of(n, pf)  # noqa: E731
        self.l_s, self.l_mid, self.l_h = L(nf), L(2 * nf), L(5 * nf)
        with torch.no_grad():
            self.f_b0 = _conv8(cell.F_B0, Lf(nf), net.bgr)
            self.p9 = _conv8(cell.prior.conv9x9, L(16), net.bgr)
            self.skip = _conv8(net.skip, Lay([(3, 8)]), net.bgr)
            prior = fold_bn(copy.deepcopy(cell.prior))
            prior.conv9x9 = nn.Identity()
            prior.refine = FastRDB(prior.refine, L(16), pad8)
            prior.outc.conv = pconv(prior.outc.conv, L(16), L(1))
            self.prior = prior
            mm = copy.deepcopy(cell.MMAM1)
            mm.MMAM_conv0 = pconv(mm.MMAM_conv0, L(1), Lf(nf // 2))
            mm.MMAM_conv1 = pconv(mm.MMAM_conv1, Lf(nf // 2), Lf(nf))
            self.MMAM1 = mm
            g2 = cell.F_B2.rdb.dense_layers[0].conv.out_channels
            self.F_B1 = FastRDB_DS(cell.F_B1, Lf(nf), L(2 * nf), pf)
            self.F_B2 = FastRDB_DS(cell.F_B2, L(2 * nf), L(2 * nf), pad8)
            assert g2 == int(nf * 3 / 2)
            lr = L(2 * nf) + L(2 * nf) + L(nf)                    # cat(mid, mid_last, s)
            self.F_R = FastRDNet(cell.F_R, lr, L(5 * nf), pad8)
            fh = cell.F_h
            self.F_h = nn.Sequential(pconv(fh[0], L(5 * nf), L(nf)), FastRDB(fh[1], L(nf), pad8),
                                     pconv(fh[2], L(nf), L(nf)))
            self.D_Net = FastRDNet(net.recons.D_Net, L(5 * nf), L(5 * nf), pad8)
            rm = net.recons.model
            self.up1 = pconv(rm[0], L(5 * nf), L(2 * nf))
            self.up2 = pconv(rm[1], L(2 * nf), Lf(nf))
            c5 = copy.deepcopy(rm[2])
            if net.bgr:
                c5.weight.copy_(c5.weight.flip(0))
                c5.bias.copy_(c5.bias.flip(0))
            self.out5 = pconv(c5, Lf(nf), Lay([(3, 8)]))
            self.to(dtype)
            if channels_last:
                self.to(memory_format=torch.channels_last)
        # float32 parts of the fusion (the channel attention's MLP and the weights it scales), in the padded layout
        lin = self.l_h * 5
        ii = lin.pos()
        ca = net.fusion.ca.conv_du
        f32 = lambda t: t.detach().float().clone()  # noqa: E731
        hid = ca[0].weight.shape[0]
        self.ca_w1 = f32(_scatter(ca[0].weight, torch.arange(hid), ii, hid, lin.n)[:, :, 0, 0])
        self.ca_b1 = f32(ca[0].bias)
        self.ca_w2 = f32(_scatter(ca[2].weight, ii, torch.arange(hid), lin.n, hid)[:, :, 0, 0])
        b2 = ca[2].bias.new_zeros(lin.n)
        b2[ii.to(b2.device)] = ca[2].bias
        self.ca_b2 = f32(b2)
        fu = pconv(net.fusion.fusion, lin, self.l_h)
        self.fu_w, self.fu_b = f32(fu.weight[:, :, 0, 0]), f32(fu.bias)
        self.dtype, self.channels_last = dtype, channels_last

    def zero_state(self, x):
        """(s, mid) zero, in the padded layouts, for x (n, ., h, w)."""
        b, _, h, w = x.shape
        return x.new_zeros(b, self.l_s.n, h // 4, w // 4), x.new_zeros(b, self.l_mid.n, h // 4, w // 4)

    def cell(self, x, s, mid_last):
        """x (1, 8, h, w) in the step's dtype/format (frame - 0.5, 5 zero channels) -> (h_t, its mean (1, C) float32,
        skip conv of the frame (1, 8, h, w), new s, new mid)."""
        f0 = self.MMAM1(self.f_b0(x), self.prior(self.p9(x)))
        mid = self.F_B2(self.F_B1(f0))
        out = self.F_R(torch.cat([mid, mid_last, s], 1))
        return out, out.float().mean((2, 3)), self.skip(x), self.F_h(out), mid

    def head(self, hs, mus, sk):
        """hs: the five cell outputs t-2 .. t+2, mus their means float32, sk the skip conv of frame t -> output
        (1, 3, h, w) float32 in [0, 1] (not clamped)."""
        with torch.autocast(hs[0].device.type, enabled=False):
            mu = torch.cat([m.float() for m in mus], 1)
            a = torch.sigmoid(F.linear(torch.relu(F.linear(mu, self.ca_w1, self.ca_b1)), self.ca_w2, self.ca_b2))
            w = (self.fu_w * a).to(self.dtype)[..., None, None]
        z = F.conv2d(torch.cat(list(hs), 1), w, self.fu_b.to(self.dtype))
        y = self.out5(self.up2(self.up1(self.D_Net(z)))) + sk
        return y[:, :3].float() + 0.5
