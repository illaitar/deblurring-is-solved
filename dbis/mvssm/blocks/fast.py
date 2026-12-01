"""dbisf-MVSSM: the same network as net.py, computed faster (MVSSM(fast=True)). Weights and names are those of dbis;
the fast path runs on copies of the modules made by FastPath (float16 or float32, channels_last), never registered as
submodules, so the state dict and the dbis path stay as they are.

What is different from the dbis path (blocks/*.py), all of it the same function up to rounding:
  * the selective scan: one Triton kernel (scan_triton.py) for both SS2D modules of a block, dt projection inside;
  * the scan orders of the four flow sectors as index tables (one gather per frame, no masks and nonzero());
  * clip of B = 1 only, frames as the batch, the (3, 1, 1) temporal convs as three matrix products on shifted frames;
  * MMamba: conv1 / conv2 folded into conv3 (1x1 after 1x1); AMDFF: the zero propagation state dropped from conv1;
  * encoder: conv_in and the two Haar splits are linear: low2 and high2 are one 6x6 stride-4 conv of the frame, high1 a
    4x4 stride-2 conv; output: Haar inverse and conv_out are one 3x3 conv at 1/2 + pixel shuffle (no 64-channel
    full-resolution map is formed);
  * keep: only the first `keep` frames of a clip are made after the Mamba layer, and inside it each block computes
    only the frames that later blocks need (a temporal kernel loses one exact frame at the end per (3,1,1) conv or
    neighbour warp: 5 per block); the benchmark's sliding window emits frame 0 of each 35-frame clip;
  * the heavy parts compiled (torch.compile) when asked."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import HWT
from .ss2d import diagonal_index
from .mamba_layer import _masks
from .scan_triton import selective_scan_sets


FSCALE = 64.0   # the scans' outputs and MSS2D.fusion_conv run divided by 64 (exact power of two): fusion_conv reaches
                # 7.8e4 on some GoPro / REDS / BSD clips (above float16's 65504); the LayerNorm after it gets x * 64 in float32


def _tok(x):
    """(n, c, h, w) channels_last -> (n, h, w, c) view."""
    return x.permute(0, 2, 3, 1)


def _untok(t):
    return t.permute(0, 3, 1, 2)


def _ln(x, w, b, scale=1.0):
    """LayerNorm over channels of (n, c, h, w) of x * scale, in float32."""
    c = x.shape[1]
    y = F.layer_norm(_tok(x).float() * scale, (c,), w, b, 1e-5)
    return _untok(y.to(x.dtype))


def _tconv(x, w, b, n_out):
    """Conv3d (3, 1, 1), padding (1, 0, 0), on frames x (T, c, h, w): out[t] = w0 x[t-1] + w1 x[t] + w2 x[t+1] + b for
    t < n_out (zero frames outside 0 .. T-1). w (3, co, ci) and b (co,) in x's dtype."""
    T = x.shape[0]
    X = _tok(x)
    y = F.linear(X[:n_out], w[1], b)
    prev = F.linear(X[:n_out - 1], w[0])
    y = y + F.pad(prev, (0, 0, 0, 0, 0, 0, 1, 0))
    nxt = F.linear(X[1:n_out + 1], w[2])
    if nxt.shape[0] < n_out:
        nxt = F.pad(nxt, (0, 0, 0, 0, 0, 0, 0, n_out - nxt.shape[0]))
    return _untok(y + nxt).contiguous(memory_format=torch.channels_last)


def _grid(h, w, device):
    gy, gx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((gx, gy), 2)[None]


def _warp(x, flow, grid):
    """flow_warp (bilinear, zeros, align_corners=True) with the grid in float32; x (n, c, h, w), flow (n, 2, h, w)."""
    h, w = x.shape[-2:]
    g = grid + flow.float().permute(0, 2, 3, 1)
    g = torch.stack((2.0 * g[..., 0] / max(w - 1, 1) - 1.0, 2.0 * g[..., 1] / max(h - 1, 1) - 1.0), dim=3)
    return F.grid_sample(x.float(), g, mode="bilinear", padding_mode="zeros", align_corners=True).to(x.dtype)


# ------------------------------------------------------------------------------------------- scan order tables
def scan_tables(h, w, device):
    """Category 0..3 = the four flow sectors of MSS2D.scan (m0, m22, m67, m112), 4 = no sector (zero output).
    fwd (5, 2, L): positions of the frame (flattened h*w) read at step l of scan 1 / 2; rev (5, 2, L): the step written
    to position q (r[q] = y[rev[q]]); cflip (5, 2): the channels of that output are reversed (released code);
    valid (5,): 0 for category 4."""
    L = h * w
    ar = torch.arange(L, device=device)
    order, inv = diagonal_index(h, w, device)
    fl = L - 1 - ar
    grid = ar.view(h, w)
    tr = grid.t().reshape(-1)
    trr = torch.arange(L, device=device).view(w, h).t().reshape(-1)
    fW = grid.flip(-1).reshape(-1)
    fH = grid.flip(-2).reshape(-1)
    fwd = torch.stack([torch.stack([ar, fl]), torch.stack([order, fl[order]]), torch.stack([tr, tr[fl]]),
                       torch.stack([fW[order], fH[order]]), torch.stack([ar, ar])])
    rev = torch.stack([torch.stack([ar, fl]), torch.stack([inv, inv[fl]]), torch.stack([trr, fl[trr]]),
                       torch.stack([inv[fl], inv]), torch.stack([ar, ar])])
    cflip = torch.tensor([[0, 0], [0, 1], [0, 0], [0, 1], [0, 0]], device=device, dtype=torch.bool)
    valid = torch.tensor([1, 1, 1, 1, 0], device=device, dtype=torch.float32)
    return fwd, rev, cflip, valid


def categories(angles):
    m0, m22, m67, m112 = _masks(angles)
    c = torch.full_like(angles, 4, dtype=torch.long)
    c = torch.where(m112, 3, c)
    c = torch.where(m67, 2, c)
    c = torch.where(m22, 1, c)
    return torch.where(m0, 0, c)


# ------------------------------------------------------------------------------------------- composite convs
@torch.no_grad()
def encoder_kernels(conv_in, c):
    """conv_in (Conv3d (1,3,3)) then Haar, Haar (HWT of the authors) as direct convs of the frame:
    low1/high1 = 4x4 stride 2 pad 1, low2/high2 = 6x6 stride 4 pad 1. Returns {name: (weight, bias)} in float64."""
    w = conv_in.weight[:, :, 0].double().cpu()
    b = conv_in.bias.double().cpu()
    wt = HWT(c).double()

    def chain(x):
        f = F.conv2d(x, w, None, padding=1)
        lo1, hi1 = wt(f)
        lo2, hi2 = wt(lo1)
        return hi1, lo2, hi2

    out = {}
    for name, k, s, which in (("high1", 4, 2, 0), ("low2", 6, 4, 1), ("high2", 6, 4, 2)):
        i0 = 3
        size = s * (i0 + 3)
        imp = torch.zeros(3 * k * k, 3, size, size, dtype=torch.float64)
        n = 0
        for ci in range(3):
            for u in range(k):
                for v in range(k):
                    imp[n, ci, s * i0 + u - 1, s * i0 + v - 1] = 1.0
                    n += 1
        r = chain(imp)[which][:, :, i0, i0]                    # (3 k k, co)
        kern = r.t().reshape(-1, 3, k, k).contiguous()
        bias = torch.zeros(kern.shape[0], dtype=torch.float64)
        if name == "low2":
            bias = b.clone()
        out[name] = (kern, bias)
    return out


@torch.no_grad()
def output_kernel(conv_out, c):
    """Haar inverse of (n, 4c, h/2, w/2) then conv_out (Conv3d (1,3,3), 64 -> 3) as one 3x3 conv (4c -> 12) followed by
    pixel_shuffle(2). Returns (weight, bias) in float64."""
    w = conv_out.weight[:, :, 0].double().cpu()
    b = conv_out.bias.double().cpu()
    wt = HWT(c).double()
    cz = 4 * c
    i0, size = 2, 6
    imp = torch.zeros(cz * 9, cz, size, size, dtype=torch.float64)
    n = 0
    for ci in range(cz):
        for u in range(3):
            for v in range(3):
                imp[n, ci, i0 + u - 1, i0 + v - 1] = 1.0
                n += 1
    full = F.conv2d(wt(imp, rev=True), w, None, padding=1)      # (cz*9, 3, 12, 12)
    r = full[:, :, 2 * i0:2 * i0 + 2, 2 * i0:2 * i0 + 2]       # (cz*9, 3, 2, 2)
    kern = r.reshape(cz, 3, 3, 3, 2, 2).permute(3, 4, 5, 0, 1, 2).reshape(12, cz, 3, 3).contiguous()
    return kern, b.repeat_interleave(4)


# ------------------------------------------------------------------------------------------- the fast path
class FastPath:
    """Copies of MVSSM's modules for inference in `dtype` (channels_last), the folded weights, and the fast forward
    pieces. net.fast_path(dtype) makes it once per dtype."""

    def __init__(self, net, dtype=torch.float16, spy_dtype=torch.float32):
        dev = next(net.parameters()).device
        self.dtype, self.spy_dtype, self.large = dtype, spy_dtype, net.large
        self.c = net.conv_in.weight.shape[0]
        cl = torch.channels_last
        def mod(m):
            m = copy.deepcopy(m).to(device=dev, dtype=dtype).eval()
            for p in m.parameters():
                if p.dim() == 4:
                    p.data = p.data.contiguous(memory_format=cl)
            return m
        self.ML = mod(net.MambaLayer)
        self.Bk, self.Fw = mod(net.Backward.EDTFF), mod(net.Forward.EDTFF)
        self.cs1, self.cs2 = mod(net.conv_scale1), mod(net.conv_scale2)
        if net.large:
            self.up1, self.down1 = mod(net.channel_up1), mod(net.channel_down1)
            self.up2, self.down2 = mod(net.channel_up2), mod(net.channel_down2)
        self.spy = copy.deepcopy(net.spynet).to(device=dev, dtype=spy_dtype).eval()
        self.FlowAvg = net.FlowAvg
        kd = lambda t: t.to(device=dev, dtype=dtype)  # noqa: E731
        ek = encoder_kernels(net.conv_in, self.c)
        self.enc = {k: (kd(w).contiguous(memory_format=cl), kd(b)) for k, (w, b) in ek.items()}
        ow, ob = output_kernel(net.conv_out, self.c)
        self.out_w, self.out_b = kd(ow).contiguous(memory_format=cl), kd(ob)
        self.blocks = []
        for blk in list(self.ML.Encoder) + list(self.ML.latent) + list(self.ML.Decoder):
            self.blocks.append(self._prep_block(blk))
        for E in (self.Bk, self.Fw):                 # AMDFF(x, 0): only the first half of conv1's inputs matters
            c = E.conv1.weight.shape[1] // 2
            E._w1 = E.conv1.weight[:, :c].contiguous(memory_format=cl)
        self._tables, self._grids = {}, {}
        self._hw = HWT.fixed_weights(self.c).to(device=dev, dtype=dtype)     # made here, not inside a compiled graph

    def _prep_block(self, blk):
        """Folded / reshaped weights of one MambaBlock (a dict next to the module)."""
        m, ms, g = blk.mamba, blk.mamba.MSS2D, blk.ffn
        c = m.conv1.weight.shape[0]
        w3 = m.conv3.weight[:, :, 0, 0].double()
        w1, w2 = m.conv1.weight[:, :, 0, 0].double(), m.conv2.weight[:, :, 0, 0].double()
        wa, wm, wb = w3[:, :c], w3[:, c:2 * c], w3[:, 2 * c:]
        W = torch.cat([wa @ w1, wm, wb @ w2], 1)
        bias = m.conv3.bias.double() + wa @ m.conv1.bias.double() + wb @ m.conv2.bias.double()
        t3 = lambda conv: (conv.weight[:, :, :, 0, 0].permute(2, 0, 1).contiguous(), conv.bias)  # noqa: E731
        s1, s2 = ms.MSS2D1, ms.MSS2D2
        f32 = lambda *ts: torch.stack([t.float() for t in ts])  # noqa: E731
        p = {"norm": (blk.norm.body.weight.float(), blk.norm.body.bias.float()),
             "w3": W.to(self.dtype)[:, :, None, None].contiguous(memory_format=torch.channels_last),
             "b3": bias.to(self.dtype),
             "ms_in": t3(ms.conv_in), "ms_out": t3(ms.conv_out), "g_in": t3(g.conv_in), "g_out": t3(g.conv_out),
             "out_norm": (ms.out_norm.weight.float(), ms.out_norm.bias.float()),
             "xproj": torch.stack([s1.x_proj_weight[0], s2.x_proj_weight[0]]),                  # (2, r+2n, d)
             "xconv_w": torch.cat([s1.x_conv.weight, s2.x_conv.weight]).float(),                # (2(r+2n), 1, 7)
             "xconv_b": torch.cat([s1.x_conv.bias, s2.x_conv.bias]).float(),
             "Wdt": f32(s1.dt_projs_weight[0], s2.dt_projs_weight[0]),
             "A": torch.stack([-torch.exp(s1.A_logs.float()), -torch.exp(s2.A_logs.float())]),
             "D": f32(s1.Ds, s2.Ds), "dtb": f32(s1.dt_projs_bias[0], s2.dt_projs_bias[0]),
             "fus_b": ms.fusion_conv.bias / FSCALE,
             "hidden": g.dconv1.weight.shape[0], "c": c}
        return blk, p

    # ---------------------------------------------------------------- helpers with caches
    def tables(self, h, w, device):
        k = (h, w)
        if k not in self._tables:
            self._tables[k] = scan_tables(h, w, device)
        return self._tables[k]

    def grid(self, h, w, device):
        k = (h, w)
        if k not in self._grids:
            self._grids[k] = _grid(h, w, device)
        return self._grids[k]

    # ---------------------------------------------------------------- flows and encoder (per frame)
    def spynet(self, a, b, chunk=8):
        """flows spynet(a, b) of frame pairs, in chunks; float32 out."""
        outs = []
        for s in range(0, a.shape[0], chunk):
            with torch.autocast("cuda", enabled=False):
                outs.append(self.spy(a[s:s + chunk].to(self.spy_dtype), b[s:s + chunk].to(self.spy_dtype)).float())
        return torch.cat(outs)

    @staticmethod
    def scale_flows(ff, bf):
        return (F.interpolate(ff, scale_factor=(0.25, 0.25), mode="bilinear"),
                F.interpolate(bf, scale_factor=(0.25, 0.25), mode="bilinear"),
                F.interpolate(ff, scale_factor=(0.125, 0.125), mode="bilinear"),
                F.interpolate(bf, scale_factor=(0.125, 0.125), mode="bilinear"))

    def angles(self, ff1):
        a = self.FlowAvg(ff1.float()).squeeze(-1).squeeze(-1)
        a = torch.atan2(a[:, 1], a[:, 0]) * 180 / torch.pi
        return torch.where(a < 0.0, a + 360.0, a)

    def encode(self, x):
        """frames (n, 3, H, W) float -> low2 (n, c', H/4, W/4) (after channel_up1 for -L), conv_scale2(high2)."""
        x = x.to(self.dtype).contiguous(memory_format=torch.channels_last)
        w, b = self.enc["low2"]
        lo2 = F.conv2d(x, w, b, stride=4, padding=1)
        w, b = self.enc["high2"]
        hi2 = self.cs2(F.conv2d(x, w, b, stride=4, padding=1))
        if self.large:
            lo2 = self.up1(lo2)
        return lo2, hi2

    def high1(self, x):
        x = x.to(self.dtype).contiguous(memory_format=torch.channels_last)
        w, b = self.enc["high1"]
        return self.cs1(F.conv2d(x, w, b, stride=2, padding=1))

    # ---------------------------------------------------------------- the Mamba layer
    def mblock_pre(self, blk, p, x, ff, bf, cut):
        """MambaBlock up to the scans. x (n, c, h, w); returns what the scans and mblock_post need."""
        n = x.shape[0]
        n1 = n - 1 if cut else n
        y = _ln(x, *p["norm"])
        grid = self.grid(x.shape[-2], x.shape[-1], x.device)
        yf = torch.cat([torch.zeros_like(y[:1]), y[:n1 - 1]]) if n1 > 1 else torch.zeros_like(y[:1])
        yb = y[1:n1 + 1]
        if yb.shape[0] < n1:
            yb = torch.cat([yb, torch.zeros_like(y[:1])])
        wf = _warp(yf, bf[:n1], grid)
        wb = _warp(yb, ff[:n1], grid)
        z = F.conv2d(torch.cat([wf, y[:n1], wb], 1), p["w3"], p["b3"])
        z = blk.mamba.resconv(z)
        ms = blk.mamba.MSS2D
        n2 = n1 - 1 if cut else n1
        z = _tconv(z, *p["ms_in"], n2)
        z = ms.dconv(z)
        return z, n2

    def scans(self, p, z, cat):
        """The two SS2D of MSS2D on the scan orders of each frame's category; z (n, 2c, h, w) -> r1 + r2 (n, 2c, h, w)."""
        n, d, h, w = z.shape
        L = h * w
        fwd, rev, cflip, valid = self.tables(h, w, z.device)
        U = _tok(z).reshape(n, L, d)
        P = fwd[cat]                                                         # (n, 2, L)
        u = torch.stack([torch.gather(U, 1, P[:, k, :, None].expand(n, L, d)) for k in range(2)])   # (2, n, L, d)
        xd = torch.einsum("knld,krd->knrl", u, p["xproj"])                   # (2, n, r+2n, L)
        rr = xd.shape[2]
        xd = xd.permute(1, 0, 2, 3).reshape(n, 2 * rr, L).float()
        xd = F.conv1d(xd, p["xconv_w"], p["xconv_b"], padding=3, groups=2 * rr)
        xd = xd.view(n, 2, rr, L).transpose(0, 1).reshape(2 * n, rr, L)
        ut = u.reshape(2 * n, L, d).transpose(1, 2).contiguous()
        run = (valid[cat] > 0).to(torch.int32).repeat(2)                    # frames without a sector: no scan
        return ut, xd.contiguous(), run, (rev[cat], cflip[cat], valid[cat], n, d, h, w)

    @staticmethod
    def unscan(y, meta):
        R, cf, valid, n, d, h, w = meta
        L = h * w
        y = y.view(2, n, d, L).transpose(2, 3)                               # (2, n, L, d)
        out = 0
        for k in range(2):
            r = torch.gather(y[k], 1, R[:, k, :, None].expand(n, L, d))
            r = torch.where(cf[:, k, None, None], r.flip(-1), r)
            out = out + r.float()
        out = torch.where(valid[:, None, None] > 0, out, 0.0).to(y.dtype)   # (y of skipped frames is unwritten)
        return _untok(out.view(n, h, w, d)).contiguous(memory_format=torch.channels_last)

    def mblock_post(self, blk, p, r, z, x, ff, bf, cut):
        ms, g = blk.mamba.MSS2D, blk.ffn
        c = p["c"]
        n2 = z.shape[0]
        x1 = _ln(F.conv2d(r, ms.fusion_conv.weight, p["fus_b"], padding=1), *p["out_norm"], scale=FSCALE)
        o = x1 * F.gelu(z[:, c:])
        n3 = n2 - 1 if cut else n2
        o = _tconv(o, *p["ms_out"], n3)
        xm = o + x[:n3]
        y = _ln(xm, *p["norm"])
        n4 = n3 - 1 if cut else n3
        hd = p["hidden"]
        q = _tconv(y, *p["g_in"], n4)
        q1 = q[:, :hd] * torch.sigmoid(g.flow_conv(torch.cat((ff[:n4], bf[:n4]), 1).to(q.dtype)))
        q = F.gelu(g.dconv1(q1)) * g.dconv2(q[:, hd:])
        n5 = n4 - 1 if cut else n4
        return _tconv(q, *p["g_out"], n5) + xm[:n5]

    def mblock(self, i, x, ff, bf, cat, cut):
        blk, p = self.blocks[i]
        z, n2 = self._pre(blk, p, x, ff, bf, cut)
        ut, xd, run, meta = self._scans(p, z, cat[:n2])
        y = selective_scan_sets(ut, xd, p["Wdt"], p["A"], p["D"], p["dtb"], out_dtype=z.dtype,
                                out_scale=1.0 / FSCALE, run=run)
        r = self._unscan(y, meta)
        return self._post(blk, p, r, z, x, ff, bf, cut)

    _pre = mblock_pre
    _scans = scans
    _unscan = unscan
    _post = mblock_post

    def compile(self, mode="default"):
        if getattr(self, "_compiled", False):
            return
        self._compiled = True
        cc = lambda f: torch.compile(f, mode=mode, dynamic=None)  # noqa: E731
        self._pre, self._scans, self._unscan, self._post = (cc(self.mblock_pre), cc(self.scans), cc(self.unscan),
                                                            cc(self.mblock_post))
        self._fusion1, self._outc = cc(self.fusion1), cc(self.out_conv)
        self._mid = cc(self.mid)

    def mamba_layer(self, x, ff1, bf1, ff2, bf2, cat, keep):
        """MambaLayer on frames x (T, c, h, w) -> its first `keep` output frames. Each block gets the frames that the
        later blocks need; a block whose input is a prefix of the clip runs in cut mode (exact frames only)."""
        T = x.shape[0]
        ML = self.ML
        ne, nl = len(ML.Encoder), len(ML.latent)
        nb = len(self.blocks)
        inp = [0] * nb                           # input frames of block i (encoder, latent, decoder in a chain; the
        out_need = keep                          # skip res1 needs inp[ne + nl] <= inp[ne] frames)
        for i in range(nb - 1, -1, -1):
            inp[i] = min(T, out_need + 5)
            out_need = inp[i]
        res = x
        for i in range(ne):
            x = self._block(i, x, ff1, bf1, cat, inp[i], T)
        res1 = x
        z = ML.down(x[:inp[ne]])
        for i in range(ne, ne + nl):
            z = self._block(i, z, ff2, bf2, cat, inp[i], T)
        m = inp[ne + nl]
        x = self._mid(z[:m], res1[:m])
        for i in range(ne + nl, nb):
            x = self._block(i, x, ff1, bf1, cat, inp[i], T)
        return x[:keep] + res[:keep]

    def mid(self, z, res1):
        return self.ML.resconv(torch.cat((self.ML.up(z), res1), dim=1))

    def _block(self, i, x, ff, bf, cat, n_in, T):
        x = x[:n_in]
        return self.mblock(i, x, ff, bf, cat, cut=n_in < T)

    # ---------------------------------------------------------------- fusion and output (per frame)
    def amdff(self, E, v):
        x = F.conv2d(v, E._w1, E.conv1.bias)
        x = E.conv2(E.act(x))
        a, b = torch.chunk(x, 2, dim=1)
        n = a.shape[0]
        g = torch.sigmoid(E.gate.conv1(torch.cat([a, b], 0)))
        x = a * g[:n] + b * g[n:]
        return E.reslayer(self.msf(E.DP, x))

    def msf(self, M, x):
        x = M.conv_in(x)
        w = M.atten(x)
        x1, x2, x3 = torch.chunk(x, 3, dim=1)
        return M.conv_out(torch.cat((self.idyn(M.DP1, x1), self.idyn(M.DP2, x2), M.DP3(x3)), dim=1) * w)

    @staticmethod
    def idyn(D, x):
        x1 = D.Block1(D.avgpool(x))
        x2 = D.Block2(D.avgpool(x1))
        x3 = D.Block2(D.avgpool(x2))
        x1 = F.interpolate(x1, scale_factor=2, mode="bilinear")
        x2 = F.interpolate(x2, scale_factor=4, mode="bilinear")
        x3 = F.interpolate(x3, scale_factor=8, mode="bilinear")
        wt = D.tokernel(torch.cat((x1, x2, x3), dim=1))
        n, _, h, w = wt.shape
        k, c = D.kernel_size, D.groups
        wt = _tok(wt).reshape(n, h, w, c, k, k)            # a view for channels_last maps
        p = (k - 1) // 2
        xp = F.pad(x, (p,) * 4)
        out = None
        for kh in range(k):
            for kw in range(k):
                t = _untok(wt[..., kh, kw]) * xp[:, :, kh:kh + h, kw:kw + w]
                out = t if out is None else out + t
        return out

    def fusion1(self, lo2, hi2):
        """Haar inverse of (low2, conv_scale2(high2)) and both AMDFF propagations, frames in a batch."""
        if self.large:
            lo2 = self.down1(lo2)
        lo1 = F.conv_transpose2d(_haar_in(torch.cat((lo2, hi2), dim=1), self.c), self._haar_w(lo2), stride=2,
                                 groups=self.c)
        if self.large:
            lo1 = self.up2(lo1)
        v = self.amdff(self.Fw, self.amdff(self.Bk, lo1.contiguous(memory_format=torch.channels_last)))
        if self.large:
            v = self.down2(v)
        return v

    def _haar_w(self, ref):
        return self._hw

    def out_conv(self, v, hi1, x):
        y = F.conv2d(torch.cat((v, hi1), dim=1), self.out_w, self.out_b, padding=1)
        return F.pixel_shuffle(y, 2).float() + x

    _fusion1 = fusion1
    _outc = out_conv
    _mid = mid

    # ---------------------------------------------------------------- whole clip
    def forward(self, x, keep=None, chunk=6, flows=None, enc=None):
        """x (T, 3, H, W) float32 (H, W multiples of 64) -> the restored first `keep` frames (keep, 3, H, W) float32.
        flows = (ff1, bf1, ff2, bf2) (scaled), enc = (low2 of all T frames, high2s of the first `keep`) may be given
        (the stream caches them); then x needs only its first `keep` frames."""
        T = x.shape[0] if enc is None else enc[0].shape[0]
        keep = T if keep is None else keep
        if flows is None:
            z = x.new_zeros((1, 2) + x.shape[2:])
            if T > 1:
                ff = self.spynet(x[:-1], x[1:])
                bf = self.spynet(x[1:], x[:-1])
                ff, bf = torch.cat((z, ff)), torch.cat((bf, z))
            else:
                ff, bf = z, z
            ff1, bf1, ff2, bf2 = self.scale_flows(ff, bf)
        else:
            ff1, bf1, ff2, bf2 = flows
        cat = categories(self.angles(ff1))
        if enc is None:
            parts = [self.encode(x[s:s + chunk]) for s in range(0, T, chunk)]
            lo2, hi2 = torch.cat([a for a, _ in parts]), torch.cat([b for _, b in parts])
        else:
            lo2, hi2 = enc
        lo2 = self.mamba_layer(lo2, ff1, bf1, ff2, bf2, cat, keep)
        out = []
        for s in range(0, keep, chunk):
            e = min(s + chunk, keep)
            v = self._fusion1(lo2[s:e], hi2[s:e])
            out.append(self._outc(v, self.high1(x[s:e]), x[s:e]))
        return torch.cat(out)


def _haar_in(x, c):
    n, _, h, w = x.shape
    return x.reshape(n, 4, c, h, w).transpose(1, 2).reshape(n, c * 4, h, w)
