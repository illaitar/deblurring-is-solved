"""dbisf (fast=True) of RT-VDBLR: the same network as one function per streamed frame.

- the two input convs (current frame; four neighbours + previous output) are one conv 18 -> 2 ch with block weights;
- every feature map can carry zero channels up to a width multiple of 8 (pad=32: 26 -> 32, 52 -> 64; exact: zero
  weights and biases, ReLU(0) = 0), so cuDNN / Triton run tensor-core tiles without padding kernels;
- weights in float16 (or float32) and channels_last, made once by fast_weights();
- the correlation of the motion unit in float32: per vertical shift one fused product-sum over the channels of a
  strided view (no 441 shifted copies), then the 5x5 average and the argmax (the flow is an integer multiple of 4);
- the warp by that flow is an integer shift (a gather with zeros outside) instead of bilinear grid_sample: the
  authors' bilinear weights at their integer positions are 1 up to float rounding of the grid (~1e-6).
"""
import torch
import torch.nn.functional as F


def _idx(groups):
    """groups [(real, padded), ...] -> the padded positions of the real channels, in order."""
    out, o = [], 0
    for real, pad in groups:
        out.append(torch.arange(real) + o)
        o += pad
    return torch.cat(out), o


def _conv(w, b, gin, gout, transposed=False):
    ii, ni = _idx(gin)
    io, no = _idx(gout)
    if transposed:                                   # ConvTranspose2d weight (in, out, kh, kw)
        nw = w.new_zeros(ni, no, *w.shape[2:])
        nw[ii[:, None], io[None, :]] = w
    else:
        nw = w.new_zeros(no, ni, *w.shape[2:])
        nw[io[:, None], ii[None, :]] = w
    nb = b.new_zeros(no)
    nb[io] = b
    return nw, nb


def fast_weights(net, pad=32, cin=24, dtype=torch.float16, pad2=None):
    """net: a loaded RTVDBLR -> dict of the padded weights (dtype, channels_last), built once."""
    ch = net.base_conv[0].out_channels
    P = max(ch, pad) if pad else ch
    Q = (pad2 or max(2 * ch, 2 * pad)) if pad else 2 * ch
    one, two = [(ch, P)], [(ch, P), (ch, P)]
    w = {}
    # stem: input cat(i_c, i_pp, i_p, r_prev, i_n, i_nn [, zeros]) -> cat(base, inp_prev)
    wb, bb = net.base_conv[0].weight, net.base_conv[0].bias
    wp, bp = net.inp_prev_conv[0].weight, net.inp_prev_conv[0].bias
    ni = max(cin, 18)
    sw = wb.new_zeros(2 * P, ni, 3, 3)
    sb = wb.new_zeros(2 * P)
    sw[:ch, :3] = wb
    sb[:ch] = bb
    sw[P:P + ch, 3:18] = wp
    sb[P:P + ch] = bp
    w["stem"] = (sw, sb)
    for u, hg in enumerate(net.HGs):
        p = f"hg{u}."
        w[p + "enc1"] = _conv(hg.enc1[0].weight, hg.enc1[0].bias, two, one)
        w[p + "enc2"] = _conv(hg.enc2[0].weight, hg.enc2[0].bias, one, one)
        w[p + "enc3"] = _conv(hg.enc3[0].weight, hg.enc3[0].bias, one, [(2 * ch, Q)])
        for r, rb in enumerate(hg.RBs):
            w[p + f"rb{r}a"] = _conv(rb[0].weight, rb[0].bias, [(2 * ch, Q)], [(2 * ch, Q)])
            w[p + f"rb{r}b"] = _conv(rb[2].weight, rb[2].bias, [(2 * ch, Q)], [(2 * ch, Q)])
        w[p + "rbend"] = _conv(hg.RB_end[0].weight, hg.RB_end[0].bias, [(2 * ch, Q)], [(2 * ch, Q)])
        w[p + "dec1"] = _conv(hg.dec1[0].weight, hg.dec1[0].bias, [(2 * ch, Q)], one, transposed=True)
        w[p + "dec2"] = _conv(hg.dec2[0].weight, hg.dec2[0].bias, one, one, transposed=True)
    for m, ml in enumerate(net.motion_layer):
        w[f"motion{m}"] = _conv(ml[0].weight, ml[0].bias, one, [(2 * ch, Q)])
    ow, ob = net.out.weight, net.out.bias
    nw = ow.new_zeros(3, P, 3, 3)
    nw[:, :ch] = ow
    w["out"] = (nw, ob.clone())
    cl = torch.channels_last
    return {k: (a.detach().to(dtype).contiguous(memory_format=cl), b.detach().to(dtype)) for k, (a, b) in w.items()}, P, ni


def _hg(w, p, x, n_rb):
    f1 = F.relu(F.conv2d(x, *w[p + "enc1"], padding=2))
    f2 = F.relu(F.conv2d(f1, *w[p + "enc2"], stride=2, padding=1))
    n0 = F.relu(F.conv2d(f2, *w[p + "enc3"], stride=2, padding=1))
    n = n0
    for r in range(n_rb):
        n = n + F.relu(F.conv2d(F.relu(F.conv2d(n, *w[p + f"rb{r}a"], padding=1)), *w[p + f"rb{r}b"], padding=1))
    n = n0 + F.relu(F.conv2d(n, *w[p + "rbend"], padding=1))
    d1 = F.relu(F.conv_transpose2d(n, *w[p + "dec1"], stride=2, padding=1))
    return F.relu(F.conv_transpose2d(d1 + f2, *w[p + "dec2"], stride=2, padding=1)) + f1


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _corr_kernel(f1, f2, out, H, W, C: tl.constexpr, CP: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
        """f1, f2 (b, h, w, C) contiguous float32 -> out (b, (2D+1)^2, h, w): sum_c f1[y, x] f2[y + dy, x + dx]."""
        px = tl.program_id(0)
        y = tl.program_id(1)
        bi = tl.program_id(2)
        K: tl.constexpr = 2 * D + 1
        xs = px * BLOCK + tl.arange(0, BLOCK)
        cs = tl.arange(0, CP)
        mx = xs < W
        mc = cs < C
        base1 = f1 + bi * H * W * C
        base2 = f2 + bi * H * W * C
        a = tl.load(base1 + (y * W + xs)[:, None] * C + cs[None, :], mask=mx[:, None] & mc[None, :], other=0.0)
        ob = out + bi * K * K * H * W + y * W + xs
        for dy in range(K):
            y2 = y + dy - D
            rok = (y2 >= 0) & (y2 < H)
            for dx in tl.static_range(K):
                x2 = xs + (dx - D)
                m = mx & (x2 >= 0) & (x2 < W) & rok
                bv = tl.load(base2 + (y2 * W + x2)[:, None] * C + cs[None, :], mask=m[:, None] & mc[None, :],
                             other=0.0)
                tl.store(ob + (dy * K + dx) * H * W, tl.sum(a * bv, axis=1), mask=mx)

    @triton.jit
    def _corr_dot_kernel(f1, f2, out, H, W, C: tl.constexpr, CP: tl.constexpr, D: tl.constexpr,
                         BLOCK: tl.constexpr, STRIP: tl.constexpr, IEEE: tl.constexpr):
        """As _corr_kernel, one dot per vertical shift: S = f1[x0:x0+BLOCK] . f2[y2, x0-D : x0-D+STRIP]^T, then
        out[dx][x] = S[x, x + dx] (the 2D+1 diagonals)."""
        px = tl.program_id(0)
        y = tl.program_id(1)
        bi = tl.program_id(2)
        K: tl.constexpr = 2 * D + 1
        x0 = px * BLOCK
        ii = tl.arange(0, BLOCK)
        jj = tl.arange(0, STRIP)
        cs = tl.arange(0, CP)
        xs = x0 + ii
        xj = x0 - D + jj
        mx = xs < W
        mc = cs < C
        base1 = f1 + bi * H * W * C
        base2 = f2 + bi * H * W * C
        a = tl.load(base1 + (y * W + xs)[:, None] * C + cs[None, :], mask=mx[:, None] & mc[None, :], other=0.0)
        ob = out + bi * K * K * H * W + y * W + xs
        rel = jj[None, :] - ii[:, None]                               # dx of S[i, j]
        mj = (xj >= 0) & (xj < W) & (jj < BLOCK + 2 * D)
        for dy in range(K):
            y2 = y + dy - D
            rok = (y2 >= 0) & (y2 < H)
            bt = tl.load(base2 + (y2 * W + xj)[None, :] * C + cs[:, None], mask=(mj & rok)[None, :] & mc[:, None],
                         other=0.0)                                    # (CP, STRIP)
            if IEEE:
                s = tl.dot(a, bt, input_precision="ieee")
            else:
                s = tl.dot(a, bt)
            for dx in tl.static_range(K):
                tl.store(ob + (dy * K + dx) * H * W, tl.sum(tl.where(rel == dx, s, 0.0), axis=1), mask=mx)

    @triton.jit
    def _corr_hpool_kernel(f1, f2, out, scratch, H, W, C: tl.constexpr, CP: tl.constexpr, D: tl.constexpr,
                           BA: tl.constexpr, STRIP: tl.constexpr, KP: tl.constexpr, PREC: tl.constexpr):
        """Correlation summed over 5 horizontal neighbours: out[b, (dy+D)K + dx+D, y, x] =
        sum_{v=-2..2} sum_c f1[y, x+v] f2[y+dy, x+v+dx] (zero outside), f1, f2 (b, h, w, C) contiguous.
        One program: row y, outputs x0 .. x0+BA-5; per dy one dot S = A (BA rows x0-2 ..) . B^T (STRIP columns
        x0-2-D ..), written to this program's scratch tile, then read back along its diagonals."""
        px = tl.program_id(0)
        y = tl.program_id(1)
        bi = tl.program_id(2)
        K: tl.constexpr = 2 * D + 1
        BO: tl.constexpr = BA - 4
        x0 = px * BO
        ii = tl.arange(0, BA)
        jj = tl.arange(0, STRIP)
        cs = tl.arange(0, CP)
        xa = x0 - 2 + ii
        xb = x0 - 2 - D + jj
        mc = cs < C
        ma = (xa >= 0) & (xa < W)
        mb = (xb >= 0) & (xb < W) & (jj < BA + 2 * D)
        base1 = f1 + bi * H * W * C
        base2 = f2 + bi * H * W * C
        a = tl.load(base1 + (y * W + xa)[:, None] * C + cs[None, :], mask=ma[:, None] & mc[None, :], other=0.0)
        pid = (bi * tl.num_programs(1) + y) * tl.num_programs(0) + px
        sc = scratch + pid * (BA * STRIP)
        io = tl.arange(0, BA)                       # output column (valid < BO)
        dd = tl.arange(0, KP)                       # dx + D (valid < K)
        mo = (io[:, None] < BO) & (x0 + io[:, None] < W) & (dd[None, :] < K)
        ob = out + bi * K * K * H * W + y * W + x0 + io[:, None] + dd[None, :] * (H * W)
        for dy in range(K):
            y2 = y + dy - D
            rok = (y2 >= 0) & (y2 < H)
            bt = tl.load(base2 + (y2 * W + xb)[None, :] * C + cs[:, None], mask=(mb & rok)[None, :] & mc[:, None],
                         other=0.0)
            s = tl.dot(a, bt, input_precision=PREC)
            tl.store(sc + ii[:, None] * STRIP + jj[None, :], s)
            tl.debug_barrier()
            acc = tl.zeros((BA, KP), dtype=tl.float32)
            for v in tl.static_range(5):
                r = io[:, None] + v
                acc += tl.load(sc + r * STRIP + r + dd[None, :], mask=mo, other=0.0)
            tl.store(ob + dy * K * (H * W), acc, mask=mo)
            tl.debug_barrier()

    @triton.jit
    def _vpool_argmax_kernel(hb, idx, H, W, NK: tl.constexpr, BLOCK: tl.constexpr):
        """idx[b, y, x] = first argmax over d of sum_{u=-2..2} hb[b, d, y+u, x] (rows outside = 0)."""
        px = tl.program_id(0)
        y = tl.program_id(1)
        bi = tl.program_id(2)
        xs = px * BLOCK + tl.arange(0, BLOCK)
        mx = xs < W
        best = tl.full((BLOCK,), float("-inf"), tl.float32)
        arg = tl.zeros((BLOCK,), dtype=tl.int32)
        base = hb + bi * NK * H * W + xs
        for d in range(NK):
            s = tl.zeros((BLOCK,), dtype=tl.float32)
            for u in tl.static_range(5):
                yy = y + u - 2
                s += tl.load(base + d * H * W + yy * W, mask=mx & (yy >= 0) & (yy < H), other=0.0)
            better = s > best
            best = tl.where(better, s, best)
            arg = tl.where(better, d, arg)
        tl.store(idx + bi * H * W + y * W + xs, arg, mask=mx)
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


CORR = "ieee"      # Triton correlation: "ieee" (one float32 dot per shift row), "tf32", "fp16" (features rounded to
                   # float16, float32 sums), "plain" (product-sums per shift, float32); torch when Triton is missing


def correlation(f1, f2, D, mode=None):
    """FlowNet2 correlation (kernel 1, stride 1, zero outside), without the 1/C: (b, (2D+1)^2, h, w) float32 from
    channel-last float32 features (b, h, w, c)."""
    b, h, w, c = f1.shape
    k = 2 * D + 1
    mode = mode or CORR
    if HAVE_TRITON and f1.is_cuda:
        out = torch.empty(b, k * k, h, w, device=f1.device, dtype=torch.float32)
        cp = max(16, triton.next_power_of_2(c))
        if mode == "plain":
            _corr_kernel[(triton.cdiv(w, 32), h, b)](f1, f2, out, h, w, C=c, CP=cp, D=D, BLOCK=32, num_warps=4)
            return out
        if mode == "fp16":
            f1, f2 = f1.half(), f2.half()
        blk = 32
        strip = triton.next_power_of_2(blk + 2 * D)
        _corr_dot_kernel[(triton.cdiv(w, blk), h, b)](f1, f2, out, h, w, C=c, CP=cp, D=D, BLOCK=blk, STRIP=strip,
                                                       IEEE=mode == "ieee", num_warps=4)
        return out
    f1, f2 = f1.permute(0, 3, 1, 2), f2.permute(0, 3, 1, 2)
    f2p = F.pad(f2, (D, D, D, D))
    rows = []
    for dy in range(k):
        win = f2p[:, :, dy:dy + h].unfold(3, w, 1)                 # (b, c, h, k, w): every horizontal shift
        rows.append((f1[:, :, :, None] * win).sum(1).permute(0, 2, 1, 3))   # (b, k, h, w)
    return torch.cat(rows, 1)


FLOW = "fused"     # "fused": Triton correlation + horizontal pool, then Triton vertical pool + argmax; else the
                   # correlation of CORR and torch's avg_pool2d + argmax
PREC = "tf32x3"    # tl.dot precision of the fused correlation: "ieee", "tf32x3" (~float32), "tf32"
_SCRATCH = {}


def _pooled_argmax(n1, n2, D):
    b, h, w, c = n1.shape
    k = 2 * D + 1
    ba, strip = 32, triton.next_power_of_2(32 + 2 * D)
    grid = (triton.cdiv(w, ba - 4), h, b)
    key = (n1.device, grid)
    if key not in _SCRATCH:
        _SCRATCH[key] = torch.empty(grid[0] * grid[1] * grid[2] * ba * strip, device=n1.device, dtype=torch.float32)
    hb = torch.empty(b, k * k, h, w, device=n1.device, dtype=torch.float32)
    _corr_hpool_kernel[grid](n1, n2, hb, _SCRATCH[key], h, w, C=c, CP=max(16, triton.next_power_of_2(c)), D=D,
                             BA=ba, STRIP=strip, KP=triton.next_power_of_2(k), PREC=PREC, num_warps=2)
    idx = torch.empty(b, h, w, device=n1.device, dtype=torch.int32)
    _vpool_argmax_kernel[(triton.cdiv(w, 128), h, b)](hb, idx, h, w, NK=k * k, BLOCK=128, num_warps=4)
    return idx


def flow_argmax(f1, f2, D=10):
    """Integer flow at the features' resolution: argmax over the (2D+1)^2 shifts of the 5x5-averaged correlation of
    the L2-normalised features (float32) -> (fx, fy), each (b, h, w) in [-D, D]."""
    n1 = F.normalize(f1.float(), p=2, dim=1).permute(0, 2, 3, 1).contiguous()
    n2 = F.normalize(f2.float(), p=2, dim=1).permute(0, 2, 3, 1).contiguous()
    k = 2 * D + 1
    if FLOW == "fused" and HAVE_TRITON and n1.is_cuda:
        idx = _pooled_argmax(n1, n2, D)
    else:
        corr = correlation(n1, n2, D)                               # index (dy + D) * k + (dx + D)
        idx = torch.argmax(F.avg_pool2d(corr, 5, stride=1, padding=2), dim=1)
    return idx % k - D, idx // k - D


def shift(x, fx, fy, scale=4):
    """Backward warp of x (b, c, H, W) by the integer flow (fx, fy) at 1/scale (times scale, nearest upsampled):
    out[y, x] = x[y + s fy, x + s fx], zero outside: a gather of whole scale x scale blocks."""
    b, c, H, W = x.shape
    h, w = fx.shape[1:]
    by = torch.arange(h, device=x.device).view(1, h, 1) + fy
    bx = torch.arange(w, device=x.device).view(1, 1, w) + fx
    ok = ((by >= 0) & (by < h) & (bx >= 0) & (bx < w)).to(x.dtype)
    bb = torch.arange(b, device=x.device).view(b, 1, 1).expand(b, h, w)
    xr = x.permute(0, 2, 3, 1).reshape(b, h, scale, w, scale * c)          # (b, h, s, w, s c), NHWC blocks
    g = xr[bb, by.clamp(0, h - 1), :, bx.clamp(0, w - 1)]                  # (b, h, w, s, s c)
    g = g * ok[..., None, None]
    return g.permute(0, 1, 3, 2, 4).reshape(b, H, W, c).permute(0, 3, 1, 2)


def fast_frame(w, P, ni, n_rb, D, i_pp, i_p, i_c, i_n, i_nn, r_prev, pre_prev, post_prev, first: bool):
    """One frame of the dbisf network. Inputs float (b, 3, h, w) in [0, 1]; pre_prev / post_prev the state (None at
    the first frame) -> (output clamped to [0, 1] float32, motion features, last unit's features)."""
    dt = w["stem"][0].dtype
    cl = torch.channels_last
    parts = [i_c, i_pp, i_p, r_prev, i_n, i_nn]
    if ni > 18:
        parts.append(i_c.new_zeros(i_c.shape[0], ni - 18, *i_c.shape[2:]))
    x = torch.cat(parts, 1).to(dt).contiguous(memory_format=cl)
    s = F.relu(F.conv2d(x, *w["stem"], padding=1))                   # cat(base, inp_prev), 2P channels
    n_ = _hg(w, "hg0.", s, n_rb)
    pre_f = F.relu(F.conv2d(s[:, :P] + n_, *w["motion0"], stride=4, padding=1))
    post = n_ if first else post_prev
    fx, fy = flow_argmax(pre_f, pre_f if first else pre_prev, D)
    n1 = _hg(w, "hg1.", torch.cat((n_, shift(post, fx, fy, 4)), 1).contiguous(memory_format=cl), n_rb)
    out = i_c + F.conv2d(n1, *w["out"], padding=1).float()
    return out.clamp(0, 1), pre_f, n1
