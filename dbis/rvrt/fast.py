"""The dbisf path of RVRT (RVRT(fast=True)): the same network and weights as dbis, run faster.

* Every tensor of the network is kept channels-last as tokens (n, t, h, w, C): the Swin layers, the linear layers and
  the convs (cuDNN channels_last) need no permutes between them.
* The guided deformable attention is one Triton kernel (gda_op): for every pixel and head it samples k and v at the
  clip_size x 3 x 3 deformed positions (bilinear, zero outside, as the authors' CUDA op and dbis' grid_sample) and
  takes the softmax average on the fly, so the sampled columns (6.4 GB per 720p clip step in dbis) are never written.
  flow_warp of the features and flows is a second Triton kernel (warp_op) on the same tokens.
* Window attention is scaled_dot_product_attention with the relative position bias and the shift mask added into one
  float mask, made once per frame size.
* Conv3d with a (1, k, k) kernel runs as conv2d over the frames; the shallow features and the reconstruction run per
  clip (their windows are (1, 8, 8), so frames never meet; the same values).
* keep=(j, ...): only these frames of the clip are reconstructed and the last propagation (forward_2) stops at the
  last clip it needs (the benchmark's sliding window emits its oldest frame: one forward_2 step instead of t / 2).
  The other outputs of the window are not used, so the kept frames are the same.
* Shallow features, the 1/4 frames and the SpyNet flows of each frame pair can come from a cache (fast_core), so a
  sliding window computes them once per frame.
* torch.compile of the per-clip blocks (fast_compile): every propagation step, the shallow features and the
  reconstruction; the loops over clips stay in Python.
"""
import functools
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .blocks.swin import compute_mask, get_window_size, window_partition, window_reverse


# ------------------------------------------------------------------------------------------------ Triton kernels
@triton.jit
def _bil(base, y, x, H, W, C, dd, pm):
    """Bilinear sample at (y, x) [BLOCK] of a channels-last map at base (row stride C), channels dd: [BLOCK, len(dd)].
    Zero outside the map, per corner (grid_sample zeros, align_corners=True)."""
    ok = pm & (y > -1.0) & (y < H) & (x > -1.0) & (x < W)
    y = tl.where(ok, y, -4.0)
    x = tl.where(ok, x, -4.0)
    y0f = tl.floor(y)
    x0f = tl.floor(x)
    ly = y - y0f
    lx = x - x0f
    hy = 1.0 - ly
    hx = 1.0 - lx
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    my0 = ok & (y0 >= 0) & (y0 < H)
    my1 = ok & (y1 >= 0) & (y1 < H)
    mx0 = (x0 >= 0) & (x0 < W)
    mx1 = (x1 >= 0) & (x1 < W)
    c = dd[None, :]
    v = tl.load(base + (y0 * W + x0)[:, None] * C + c, mask=(my0 & mx0)[:, None], other=0.0).to(tl.float32) \
        * (hy * hx)[:, None]
    v += tl.load(base + (y0 * W + x1)[:, None] * C + c, mask=(my0 & mx1)[:, None], other=0.0).to(tl.float32) \
        * (hy * lx)[:, None]
    v += tl.load(base + (y1 * W + x0)[:, None] * C + c, mask=(my1 & mx0)[:, None], other=0.0).to(tl.float32) \
        * (ly * hx)[:, None]
    v += tl.load(base + (y1 * W + x1)[:, None] * C + c, mask=(my1 & mx1)[:, None], other=0.0).to(tl.float32) \
        * (ly * lx)[:, None]
    return v


@triton.jit
def _bil3(base, y, x, H, W, C, c, pm):
    """_bil for a [1, HPG, D] channel tensor c: [BLOCK, HPG, D]."""
    ok = pm & (y > -1.0) & (y < H) & (x > -1.0) & (x < W)
    y = tl.where(ok, y, -4.0)
    x = tl.where(ok, x, -4.0)
    y0f = tl.floor(y)
    x0f = tl.floor(x)
    ly = y - y0f
    lx = x - x0f
    hy = 1.0 - ly
    hx = 1.0 - lx
    y0 = y0f.to(tl.int32)
    x0 = x0f.to(tl.int32)
    y1 = y0 + 1
    x1 = x0 + 1
    my0 = ok & (y0 >= 0) & (y0 < H)
    my1 = ok & (y1 >= 0) & (y1 < H)
    mx0 = (x0 >= 0) & (x0 < W)
    mx1 = (x1 >= 0) & (x1 < W)
    v = tl.load(base + (y0 * W + x0)[:, None, None] * C + c, mask=(my0 & mx0)[:, None, None], other=0.0) \
        .to(tl.float32) * (hy * hx)[:, None, None]
    v += tl.load(base + (y0 * W + x1)[:, None, None] * C + c, mask=(my0 & mx1)[:, None, None], other=0.0) \
        .to(tl.float32) * (hy * lx)[:, None, None]
    v += tl.load(base + (y1 * W + x0)[:, None, None] * C + c, mask=(my1 & mx0)[:, None, None], other=0.0) \
        .to(tl.float32) * (ly * hx)[:, None, None]
    v += tl.load(base + (y1 * W + x1)[:, None, None] * C + c, mask=(my1 & mx1)[:, None, None], other=0.0) \
        .to(tl.float32) * (ly * lx)[:, None, None]
    return v


@triton.jit
def _gda_kernel(Q, K, V, OFF, OUT, H, W, scale, CS: tl.constexpr, DG: tl.constexpr, HEADS: tl.constexpr,
                D: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr):
    """One program: BLOCK pixels of output frame b, the HPG heads of deformable group g (they share the offsets)."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    b = tl.program_id(2)
    HW = H * W
    C: tl.constexpr = HEADS * D
    HPG: tl.constexpr = HEADS // (DG // 2)
    KK: tl.constexpr = KH * KW
    NOFF: tl.constexpr = CS * DG * KK * 2
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    pm = pix < HW
    py = (pix // W).to(tl.float32)
    px = (pix % W).to(tl.float32)
    c = (tl.arange(0, HPG)[:, None] * D + tl.arange(0, D)[None, :])[None, :, :] + g * (HPG * D)
    row = (b * HW + pix).to(tl.int64)
    q = tl.load(Q + row[:, None, None] * C + c, mask=pm[:, None, None], other=0.0).to(tl.float32) * scale
    vg = DG // 2 + g
    clip = b // CS
    bb = b % CS
    m_i = tl.full([BLOCK, HPG], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK, HPG], tl.float32)
    acc = tl.zeros([BLOCK, HPG, D], tl.float32)
    for nn in tl.static_range(CS):
        fr = (clip * CS + (bb + nn) % CS).to(tl.int64)
        kb = K + fr * HW * C
        vb = V + fr * HW * C
        ob = OFF + (b * NOFF + nn * (DG * KK * 2)).to(tl.int64) * HW + pix      # planar offsets (B, NOFF, h, w)
        for kp in tl.static_range(KK):
            yy = py + (kp // KW - PAD)
            xx = px + (kp % KW - PAD)
            oky = tl.load(ob + ((g * KK + kp) * 2) * HW, mask=pm, other=0.0)
            okx = tl.load(ob + ((g * KK + kp) * 2 + 1) * HW, mask=pm, other=0.0)
            ks = _bil3(kb, yy + oky, xx + okx, H, W, C, c, pm)
            s = tl.sum(q * ks, 2)
            ovy = tl.load(ob + ((vg * KK + kp) * 2) * HW, mask=pm, other=0.0)
            ovx = tl.load(ob + ((vg * KK + kp) * 2 + 1) * HW, mask=pm, other=0.0)
            vs = _bil3(vb, yy + ovy, xx + ovx, H, W, C, c, pm)
            m_new = tl.maximum(m_i, s)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            acc = acc * alpha[:, :, None] + p[:, :, None] * vs
            l_i = l_i * alpha + p
            m_i = m_new
    out = acc / l_i[:, :, None]
    tl.store(OUT + row[:, None, None] * C + c, out.to(OUT.dtype.element_ty), mask=pm[:, None, None])


GDA_CFG = {"block": 128, "warps": 16}


@triton.jit
def _warp_kernel(X, FL, OUT, H, W, C: tl.constexpr, CB: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    n = tl.program_id(2)
    HW = H * W
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    pm = pix < HW
    row = (n * HW + pix).to(tl.int64)
    fx = tl.load(FL + row * 2, mask=pm, other=0.0).to(tl.float32)
    fy = tl.load(FL + row * 2 + 1, mask=pm, other=0.0).to(tl.float32)
    y = (pix // W).to(tl.float32) + fy
    x = (pix % W).to(tl.float32) + fx
    dd = cb * CB + tl.arange(0, CB)
    v = _bil(X + n.to(tl.int64) * HW * C, y, x, H, W, C, dd, pm)
    tl.store(OUT + row[:, None] * C + dd[None, :], v.to(OUT.dtype.element_ty), mask=pm[:, None])


@torch.library.custom_op("dbisrvrt::gda", mutates_args=())
def gda_op(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, off: torch.Tensor, heads: int, dg: int,
           cs: int) -> torch.Tensor:
    """q (B, h, w, C), k and v (B, h, w, C) (B = clips * cs frames), off (B, cs * dg * 9 * 2, h, w) float32 ->
    (B, h, w, C): the authors' deform_attn (3x3 window, stride 1, padding 1)."""
    q, k, v, off = q.contiguous(), k.contiguous(), v.contiguous(), off.contiguous()
    B, H, W, C = q.shape
    out = torch.empty_like(q)
    blk = GDA_CFG["block"]
    _gda_kernel[(triton.cdiv(H * W, blk), dg // 2, B)](q, k, v, off, out, H, W, (C // heads) ** -0.5, CS=cs, DG=dg,
                                                       HEADS=heads, D=C // heads, KH=3, KW=3, PAD=1, BLOCK=blk,
                                                       num_warps=GDA_CFG["warps"])
    return out


@gda_op.register_fake
def _(q, k, v, off, heads, dg, cs):
    return torch.empty_like(q)


@torch.library.custom_op("dbisrvrt::warp", mutates_args=())
def warp_op(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """x (N, h, w, C) warped by flow (N, h, w, 2) (x then y, pixels): the authors' flow_warp (bilinear, zeros,
    align_corners=True) on channels-last maps."""
    x, flow = x.contiguous(), flow.contiguous()
    N, H, W, C = x.shape
    out = torch.empty_like(x)
    cb = 64 if C % 64 == 0 else (32 if C % 32 == 0 else C)
    blk = 64 if cb >= 32 else 256
    _warp_kernel[(triton.cdiv(H * W, blk), C // cb, N)](x, flow, out, H, W, C=C, CB=cb, BLOCK=blk, num_warps=4)
    return out


@warp_op.register_fake
def _(x, flow):
    return torch.empty_like(x)


# ------------------------------------------------------------------------------------------------ layers on tokens
def _conv(conv, x, act=False):
    """A Conv3d with a (1, k, k) kernel on tokens (N, h, w, Cin) -> (N, h', w', Cout), cuDNN channels_last."""
    y = F.conv2d(x.permute(0, 3, 1, 2), conv.weight[:, :, 0], conv.bias, conv.stride[1:], conv.padding[1:],
                 conv.dilation[1:], conv.groups)
    if act:
        y = F.leaky_relu(y, 0.1)
    return y.permute(0, 2, 3, 1)


def _lin(conv, x):
    """A 1x1x1 Conv3d as a linear layer on tokens."""
    return F.linear(x, conv.weight.flatten(1), conv.bias)


def _stl(blk, x, bm):
    """STL.forward on tokens (B, D, H, W, C); bm: (heads, N, N) bias or (nW, heads, N, N) bias + shift mask."""
    B, D, H, W, C = x.shape
    ws, ss = get_window_size((D, H, W), blk.window_size, blk.shift_size)
    h = blk.norm1(x)
    pd, pb, pr = (ws[0] - D % ws[0]) % ws[0], (ws[1] - H % ws[1]) % ws[1], (ws[2] - W % ws[2]) % ws[2]
    if pd or pb or pr:
        h = F.pad(h, (0, 0, 0, pr, 0, pb, 0, pd))
    _, Dp, Hp, Wp, _ = h.shape
    shifted = any(i > 0 for i in ss)
    if shifted:
        h = torch.roll(h, shifts=(-ss[0], -ss[1], -ss[2]), dims=(1, 2, 3))
    win = window_partition(h, ws)
    a = blk.attn
    BW, N, _ = win.shape
    nh = a.num_heads
    hd = C // nh
    qkv = a.qkv_self(win).view(BW, N, 3, nh, hd).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    if shifted:
        nW = bm.shape[0]
        o = F.scaled_dot_product_attention(q.reshape(B, nW * nh, N, hd), k.reshape(B, nW * nh, N, hd),
                                           v.reshape(B, nW * nh, N, hd), attn_mask=bm.view(1, nW * nh, N, N))
    else:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bm.unsqueeze(0))
    o = a.proj(o.reshape(BW, nh, N, hd).transpose(1, 2).reshape(BW, N, C))
    h = window_reverse(o.view(-1, *(ws + (C,))), ws, B, Dp, Hp, Wp)
    if shifted:
        h = torch.roll(h, shifts=ss, dims=(1, 2, 3))
    if pd or pb or pr:
        h = h[:, :D, :H, :W, :]
    x = x + h
    return x + blk.mlp(blk.norm2(x))


def _rstb_conv(m, x, bms):
    """RSTBWithInputConv on tokens (n, D, h, w, Cin) -> (n, D, h, w, dim); bms: per RSTB a list per STL."""
    n, D, h, w, _ = x.shape
    y = _conv(m.main[1], x.flatten(0, 1))
    y = m.main[3](y.reshape(n, D, h, w, -1))
    for r, bm in zip(m.main[5], bms):
        z = y
        for blk, b in zip(r.residual_group.blocks, bm):
            z = _stl(blk, z, b)
        y = y + r.linear(z)
    return m.main[7](y)


def _bias(blk, N):
    a = blk.attn
    return a.relative_position_bias_table[a.relative_position_index[:N, :N].reshape(-1)].reshape(N, N, -1) \
        .permute(2, 0, 1).float()


def rstb_masks(m, D, H, W, dtype, device):
    """The float masks of every STL of an RSTBWithInputConv for tokens (., D, H, W, .)."""
    out = []
    for r in m.main[5]:
        stg = r.residual_group
        ws, ss = get_window_size((D, H, W), stg.window_size, stg.shift_size)
        dims = [-(-s // w) * w for s, w in zip((D, H, W), ws)]
        mask = compute_mask(*dims, ws, ss, device)
        N = math.prod(ws)
        lst = []
        for blk in stg.blocks:
            _, bss = get_window_size((D, H, W), blk.window_size, blk.shift_size)
            b = _bias(blk, N).to(device)
            if any(i > 0 for i in bss):
                b = b[None] + mask[:, None, :N, :N]
            lst.append(b.to(dtype).contiguous())
        out.append(lst)
    return out


# ------------------------------------------------------------------------------------------------ units (compiled)
def _u_shallow(net, lq, bms):
    """Frames (N, 3, H, W) -> shallow features (N, h/4, w/4, C)."""
    fe = net.feat_extract
    x = F.leaky_relu(F.conv2d(lq, fe[1].weight[:, :, 0], fe[1].bias, 2, 1), 0.1)
    x = F.leaky_relu(F.conv2d(x, fe[3].weight[:, :, 0], fe[3].bias, 2, 1), 0.1).permute(0, 2, 3, 1)
    return _rstb_conv(fe[6], x.unsqueeze(1), bms)[:, 0]


def _gda(pack, q, k, v, fw, fl, ret):
    """GuidedDeformAttnPack.forward on tokens: q, k, v, fw[0], fw[1] (n, cs, h, w, C), fl[0], fl[1] (n, cs, h, w, 2)."""
    n, cs, h, w, c = q.shape
    co = pack.conv_offset
    x = torch.cat([q, fw[0], fw[1], fl[0], fl[1]], -1).flatten(0, 1)
    x = F.leaky_relu(_lin(co[0], x), 0.1)
    for i in (2, 4, 6, 8):
        x = _conv(co[i], x, act=True)
    off = pack.max_residue_magnitude * torch.tanh(_lin(co[10], x).float())
    half = off.shape[-1] // 2
    o1 = off[..., :half] + fl[0].flatten(0, 1).flip(-1).repeat(1, 1, 1, half // 2)
    o2 = off[..., half:] + fl[1].flatten(0, 1).flip(-1).repeat(1, 1, 1, half // 2)
    qp = pack.proj_q[1](q).flatten(0, 1)
    kp = pack.proj_k[1](k).flatten(0, 1)
    vp = pack.proj_v[1](v).flatten(0, 1)
    a = gda_op(qp, kp.to(qp.dtype), vp.to(qp.dtype), torch.cat([o1, o2], -1).permute(0, 3, 1, 2).contiguous(),
               pack.attention_heads,
               pack.deformable_groups, cs)
    a = pack.proj[1](a)
    a = (a + pack.mlp[1](a)).view(n, cs, h, w, c)
    if not ret:
        return a, None, None
    f1 = o1.view(n, cs, h, w, half // 2, 2).mean(4).flip(-1)
    f2 = o2.view(n, cs, h, w, half // 2, 2).mean(4).flip(-1)
    return a, f1, f2


def _warp(x, fl):
    """x (n, cs, h, w, C) warped by fl (n, cs, h, w, 2)."""
    return warp_op(x.flatten(0, 1), fl.flatten(0, 1).float()).view(x.shape)


def _u_step(net, name, feat_prop, feat_q, feat_k, fa, fb, fc, others, bms, sdt):
    """One clip step of propagate() after the first clip. "_1" modules: fa, fb, fc = flow_n01, flow_n12, flow_n23
    (n, h, w, 2); "_2": fa, fb = the flows the "_1" module returned for this clip. Returns feat_prop (float32), the
    stored copy (sdt) and the updated flows."""
    first = name.endswith("_1")
    if name.startswith("backward"):
        others, feat_q, feat_k = [o.flip(1) for o in others], feat_q.flip(1), feat_k.flip(1)
    if first:
        f02 = fb + warp_op(fa, fb)
        f13 = fc + warp_op(fb, fc)
        f03 = fc + warp_op(f02, fc)
        fl1, fl2 = torch.stack([f02, f13], 1), torch.stack([fb, f03], 1)
    else:
        fl1, fl2 = fa, fb
    fw1 = _warp(feat_prop, fl1)
    fw2 = _warp(feat_prop.flip(1), fl2)
    feat_prop, u1, u2 = _gda(net.deform_align[name], feat_q, feat_k, feat_prop, (fw1, fw2), (fl1, fl2), first)
    feat_prop = feat_prop.float()
    feat_prop = feat_prop + _rstb_conv(net.backbone[name], torch.cat(list(others) + [feat_prop.to(sdt)], -1), bms)
    st = feat_prop.to(sdt)
    return feat_prop, st.flip(1) if name.startswith("backward") else st, u1, u2


def _u_first(net, name, others, bms, sdt):
    """The first clip step (no alignment): feat_prop = 0 + backbone(cat(others, 0))."""
    if name.startswith("backward"):
        others = [o.flip(1) for o in others]
    z = torch.zeros_like(others[0], dtype=sdt)
    feat_prop = _rstb_conv(net.backbone[name], torch.cat(list(others) + [z], -1), bms).float()
    st = feat_prop.to(sdt)
    return feat_prop, st.flip(1) if name.startswith("backward") else st


def _u_recon(net, hr, lq, bms):
    """hr (N, h, w, 5C) tokens, lq (N, 3, H, W) -> (N, 3, H, W) float32."""
    x = _rstb_conv(net.reconstruction, hr.unsqueeze(1), bms)[:, 0]
    x = F.leaky_relu(_lin(net.conv_before_upsampler[0], x), 0.1).permute(0, 3, 1, 2)
    up = net.upsampler
    for i in range(0, len(up) - 1, 5):
        x = F.leaky_relu(F.pixel_shuffle(F.conv2d(x, up[i].weight[:, :, 0], up[i].bias, 1, 1), 2), 0.1)
    x = F.conv2d(x, up[len(up) - 1].weight[:, :, 0], up[len(up) - 1].bias, 1, 1)
    x = F.conv2d(x, net.conv_last.weight[:, :, 0], net.conv_last.bias, 1, 1)
    return x.float() + lq


# ------------------------------------------------------------------------------------------------ tiles
def tile_plan(h, w, size, ov):
    """The authors' test_clip tiles: top-left corners of size x size tiles with stride size - ov."""
    stride = size - ov
    h_idx = list(range(0, h - size, stride)) + [max(0, h - size)]
    w_idx = list(range(0, w - size, stride)) + [max(0, w - size)]
    return h_idx, w_idx, [(i, j) for i in h_idx for j in w_idx]


def tile_weights(h_idx, w_idx, size, ov, device):
    """Per tile the authors' mask (ov // 2 px dropped at every inner border) (n_tiles, size, size)."""
    q = ov // 2
    m = torch.ones(len(h_idx) * len(w_idx), size, size, device=device)
    for k, (i, j) in enumerate((i, j) for i in h_idx for j in w_idx):
        if i < h_idx[-1]:
            m[k, -q:, :] = 0
        if j < w_idx[-1]:
            m[k, :, -q:] = 0
        if i > h_idx[0]:
            m[k, :q, :] = 0
        if j > w_idx[0]:
            m[k, :, :q] = 0
    return m


def tile_blend(out, boxes, mask, b, h, w):
    """out (n_tiles * b, ..., size, size), tiles in the order of boxes -> (b, ..., h, w): sum of the masked tiles over
    the sum of the masks, added in the authors' order."""
    size = out.shape[-1]
    E = out.new_zeros((b,) + tuple(out.shape[1:-2]) + (h, w))
    Wt = torch.zeros(h, w, device=out.device)
    for m, (i, j) in enumerate(boxes):
        E[..., i:i + size, j:j + size].add_(out[m * b:(m + 1) * b] * mask[m])
        Wt[i:i + size, j:j + size].add_(mask[m])
    return E.div_(Wt)


# ------------------------------------------------------------------------------------------------ the mixin
class FastRVRT:
    """Mixed into RVRT; used when RVRT(fast=True)."""

    def fast_tiled(self, x, o, run):
        """The authors' spatial tiles (test_clip) with o["batch"] tiles per network call: x (b, d, 3, h, w)."""
        b, d, c, h, w = x.shape
        size, ov = o["tile"], o["tile_overlap"]
        size, ov = (size if isinstance(size, int) else size[0]), (ov if isinstance(ov, int) else ov[0])
        h_idx, w_idx, boxes = tile_plan(h, w, size, ov)
        mask = tile_weights(h_idx, w_idx, size, ov, x.device)
        outs = []
        for k in range(0, len(boxes), o["batch"]):
            outs.append(run(torch.cat([x[..., i:i + size, j:j + size] for i, j in boxes[k:k + o["batch"]]])))
        return tile_blend(torch.cat(outs), boxes, mask, b, h, w)

    def fast_compile(self, compiler=None):
        """Compile the per-clip units with compiler(fn) (default: torch.compile, mode default, dynamic=False)."""
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 512)
        if compiler is None:
            compiler = functools.partial(torch.compile, mode="default", dynamic=False)
        u = {"shallow": compiler(functools.partial(_u_shallow, self)),
             "recon": compiler(functools.partial(_u_recon, self))}
        for name in ("backward_1", "forward_1", "backward_2", "forward_2"):
            u["step_" + name] = compiler(functools.partial(_u_step, self, name))
            u["first_" + name] = compiler(functools.partial(_u_first, self, name))
        object.__setattr__(self, "_units", u)

    def _unit(self, key):
        u = getattr(self, "_units", None)
        if u is not None:
            return u[key]
        if key == "shallow":
            return functools.partial(_u_shallow, self)
        if key == "recon":
            return functools.partial(_u_recon, self)
        kind, name = key.split("_", 1)
        return functools.partial(_u_step if kind == "step" else _u_first, self, name)

    def _masks(self, key, m, D, h, w, dtype, device):
        cache = self.__dict__.setdefault("_mask_cache", {})
        k = (key, D, h, w, dtype, str(device))
        if k not in cache:
            cache[k] = rstb_masks(m, D, h, w, dtype, device)
        return cache[k]

    def _sdt(self):
        return torch.float16 if torch.is_autocast_enabled("cuda") else torch.float32

    def fast_frame(self, lq):
        """Per-frame part: lq (N, 3, H, W) -> (lq_down (N, 3, H/4, W/4), shallow (N, h, w, C) in the stored dtype)."""
        n, _, H, W = lq.shape
        lqd = F.interpolate(lq, scale_factor=0.25, mode="bicubic")
        h, w = (H + 1) // 2, (W + 1) // 2
        h, w = (h + 1) // 2, (w + 1) // 2
        sdt = self._sdt()
        bms = self._masks("fx", self.feat_extract[6], 1, h, w, sdt, lq.device)
        return lqd, self._unit("shallow")(lq, bms).to(sdt)

    def fast_flow(self, a, b):
        """SpyNet flow of frame pairs (N, 3, h, w) -> tokens (N, h, w, 2) float32 (spynet(a, b): b warped onto a).
        In float32 unless spynet_amp (then in the ambient autocast)."""
        if self.fast_spynet_amp:
            return self.spynet(a, b).float().permute(0, 2, 3, 1).contiguous()
        with torch.autocast("cuda", enabled=False):
            return self.spynet(a.float(), b.float()).permute(0, 2, 3, 1).contiguous()

    def fast_forward(self, lqs, keep=None):
        """lqs (n, t, 3, H, W), t even, H and W multiples of 4 -> (n, t, 3, H, W) float32 (keep: those frames)."""
        n, t, _, H, W = lqs.shape
        mirror = False
        if t % 2 == 0:
            a, b = torch.chunk(lqs, 2, dim=1)
            mirror = bool(torch.norm(a - b.flip(1)) == 0)
        cs = self.clip_size
        lqd, sh = [], []
        for s in range(0, t, cs):
            d_, f_ = self.fast_frame(lqs[:, s:s + cs].flatten(0, 1))
            lqd.append(d_.view(n, cs, *d_.shape[1:]))
            sh.append(f_.view(n, cs, *f_.shape[1:]))
        lqd, sh = torch.cat(lqd, 1), torch.cat(sh, 1)
        fb, ff = [], []
        for s in range(0, t - 1, 8):
            e = min(s + 8, t - 1)
            a, b = lqd[:, s:e].flatten(0, 1), lqd[:, s + 1:e + 1].flatten(0, 1)
            fb.append(self.fast_flow(a, b).view(n, e - s, *sh.shape[2:4], 2))
            if not mirror:
                ff.append(self.fast_flow(b, a).view(n, e - s, *sh.shape[2:4], 2))
        fb = torch.cat(fb, 1)
        ff = torch.cat(ff, 1) if ff else None
        return self.fast_core(lqs, sh, ff, fb, keep)

    def fast_core(self, lqs, shallow, ff, fb, keep=None):
        """lqs (n, t, 3, H, W), shallow (n, t, h, w, C), flows forward / backward (n, t - 1, h, w, 2) (ff None: the
        mirror case) -> (n, len(keep) or t, 3, H, W) float32."""
        n, t, _, H, W = lqs.shape
        cs = self.clip_size
        nc = t // cs
        h, w = shallow.shape[2:4]
        sdt = self._sdt()
        dev = lqs.device
        keep = list(range(t)) if keep is None else list(keep)
        need = max(keep) // cs                      # forward_2 must reach this clip
        feats = {"shallow": [shallow[:, i * cs:(i + 1) * cs] for i in range(nc)]}
        upd = {}
        for it in (1, 2):
            for direction in ("backward", "forward"):
                name = f"{direction}_{it}"
                flows = fb if direction == "backward" else (ff if ff is not None else fb.flip(1))
                last = list(feats)[-1]
                back = direction == "backward"
                bms = self._masks(name, self.backbone[name], cs, h, w, sdt, dev)
                tf = flows.shape[1]
                if back:
                    flow_idx = list(range(0, tf + 1))[::-1]
                    clip_idx = list(range(0, (tf + 1) // cs))[::-1]
                else:
                    flow_idx = list(range(-1, tf))
                    clip_idx = list(range(0, (tf + 1) // cs))
                stop = len(clip_idx) if not (name == "forward_2") else need + 1
                if it == 1:
                    upd[name] = []
                out = []
                feat_prop = None
                for i in range(stop):
                    ic = clip_idx[i]
                    others = [feats[k][ic] for k in feats]              # flipped inside the units
                    if i == 0:
                        feat_prop, st = self._unit("first_" + name)(others, bms, sdt)
                    else:
                        fq, fk = feats[last][ic], feats[last][clip_idx[i - 1]]
                        if it == 1:
                            fa, fb_, fc = (flows[:, flow_idx[cs * i - 1]], flows[:, flow_idx[cs * i]],
                                           flows[:, flow_idx[cs * i + 1]])
                        else:
                            old = upd[name.replace("_2", "_1")][i - 1]
                            fa, fb_, fc = old[0], old[1], None
                        feat_prop, st, u1, u2 = self._unit("step_" + name)(feat_prop, fq, fk, fa, fb_, fc, others,
                                                                           bms, sdt)
                        if it == 1:
                            upd[name].append((u1, u2))
                    out.append(st)
                if back:
                    out = out[::-1]                                     # stored unflipped by the units
                feats[name] = out
        bms = self._masks("recon", self.reconstruction, 1, h, w, sdt, dev)
        keys = list(feats)
        res = []
        for ic in sorted({j // cs for j in keep}):
            js = [j % cs for j in keep if j // cs == ic]
            hr = torch.cat([feats[k][ic][:, js] for k in keys], -1).flatten(0, 1)
            lq = lqs[:, [ic * cs + j for j in js]].flatten(0, 1)
            res.append(self._unit("recon")(hr, lq, bms).view(n, len(js), 3, H, W))
        return torch.cat(res, 1)
