"""dbisf-HINet: the inference graph of HINet in float16, channels-last, with exact linear folds and, at the levels of
net.tri_levels (default: full and half resolution), every UNetConvBlock as two multi-source Triton convs
(triton_conv.py). prepare() derives the fast weights once from the loaded state dict; forward(net, x) runs them.

Changes against the dbis graph (all exact algebra; the outputs differ from dbis by float16 rounding only):
  * cat12 (1x1 over [conv_02(image), SAM feature]) splits into a 3x3 conv on the image (cat12's first half composed
    with conv_02) and a 1x1 on the SAM feature; conv_01 and that conv are one conv on the image (RGB padded with
    zero channels).
  * Triton levels: a UNetConvBlock is conv_1 (+ bias, LeakyReLU) and one kernel for conv_2 + bias + LeakyReLU + the
    identity 1x1 + (stage 2) csff_enc and csff_dec 3x3 convs + their biases, accumulated in float32; up blocks read
    [upsampled, bridge] in place (no concat).
  * Other levels: skip_conv_1[i] and csff_enc read the same stage-1 skip: one conv with both outputs; residual adds
    are left to torch.compile's fusion.
  * SAM's conv1 and conv2 read the same map: one conv 64 -> 72 (67 used).
  * ConvTranspose2d(k=2, s=2) as one matrix product to 4 x C channels and a pixel shuffle.
  * 1x1 convs as matrix products on the channels-last map; Half Instance Normalization with float32 statistics.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import triton_conv as T

CL = torch.channels_last
SLOPE = 0.2
TRI_PREP = (0, 1, 2)          # levels whose Triton weights are prepared (net.tri_levels must be a subset)


def _w(t):
    t = t.detach().to(torch.float16)
    return t.contiguous(memory_format=CL) if t.dim() == 4 else t.contiguous()


def _pad_out(w, b, n):
    """Zero output channels up to n (tensor-core aligned outputs)."""
    k = n - w.shape[0]
    if k > 0:
        w = torch.cat([w, w.new_zeros(k, *w.shape[1:])])
        b = torch.cat([b, b.new_zeros(k)])
    return w, b


def _pad_in(w, n):
    return torch.cat([w, w.new_zeros(w.shape[0], n - w.shape[1], *w.shape[2:])], 1)


@torch.no_grad()
def prepare(net):
    """Derive the float16 weights of the fast graph from net's (float32) weights; stored as non-persistent buffers of
    net.fw (so the state dict and the dbis weights are unchanged)."""
    fw = nn.Module()
    put = lambda name, t: fw.register_buffer(name, _w(t), persistent=False)  # noqa: E731
    put32 = lambda name, t: fw.register_buffer(name, t.detach().float().clone(), persistent=False)  # noqa: E731
    putT = lambda name, t: fw.register_buffer(name, T.weight(t), persistent=False)  # noqa: E731
    d1, d2 = net.down_path_1, net.down_path_2
    depth = net.depth
    # image convs: [conv_01 | cat12[:, :wf] o conv_02]
    c01, c02, cat = net.conv_01, net.conv_02, net.cat12
    wf = c01.out_channels
    a = cat.weight[:, :wf, 0, 0]
    w_02 = torch.einsum("oc,cikl->oikl", a, c02.weight)
    b_02 = a @ c02.bias + cat.bias
    w = torch.cat([c01.weight, w_02])
    put("img_w", _pad_in(w, 8))
    put("img_b", torch.cat([c01.bias, b_02]))
    putT("img_t", _pad_in(w, 16))
    put32("img_tb", torch.cat([c01.bias, b_02]))
    put("cat12_w", cat.weight[:, wf:, 0, 0])
    # blocks
    for s, path in (("e", d1), ("d", d2)):
        for i, blk in enumerate(path):
            p = f"{s}{i}_"
            put(p + "w1", blk.conv_1.weight)
            put(p + "b1", blk.conv_1.bias)
            put(p + "w2", blk.conv_2.weight)
            put(p + "b2", blk.conv_2.bias)
            put(p + "wi", blk.identity.weight[:, :, 0, 0])
            put(p + "bi", blk.identity.bias)
            if blk.use_HIN:
                put32(p + "ng", blk.norm.weight)
                put32(p + "nb", blk.norm.bias)
            if blk.has_down:
                put(p + "wd", blk.downsample.weight)
            if s == "d" and blk.has_down:
                put(p + "wcd", blk.csff_dec.weight)
                put(p + "bcd", blk.csff_dec.bias)
            if i in TRI_PREP and not blk.use_HIN:
                putT(p + "t1", blk.conv_1.weight)
                put32(p + "tb1", blk.conv_1.bias)
                putT(p + "t2", blk.conv_2.weight)
                put32(p + "tb2", blk.conv_2.bias)
                putT(p + "ti", blk.identity.weight)
                bpost = blk.identity.bias
                if s == "d" and blk.has_down:
                    putT(p + "tce", blk.csff_enc.weight)
                    putT(p + "tcd", blk.csff_dec.weight)
                    bpost = bpost + blk.csff_enc.bias + blk.csff_dec.bias
                put32(p + "tbp", bpost)
    # stage-1 skips: skip_conv_1[i] and csff_enc of down_path_2[j], j = depth - 2 - i
    for i, sk in enumerate(net.skip_conv_1):
        j = depth - 2 - i
        ce = d2[j].csff_enc
        put(f"s1_{i}_w", torch.cat([sk.weight, ce.weight]))
        put(f"s1_{i}_b", torch.cat([sk.bias, ce.bias]))
        put(f"s2_{i}_w", net.skip_conv_2[i].weight)
        put(f"s2_{i}_b", net.skip_conv_2[i].bias)
        if j in TRI_PREP:
            putT(f"s1_{i}_t", sk.weight)
            put32(f"s1_{i}_tb", sk.bias)
            putT(f"s2_{i}_t", net.skip_conv_2[i].weight)
            put32(f"s2_{i}_tb", net.skip_conv_2[i].bias)
    for s, path in (("u", net.up_path_1), ("v", net.up_path_2)):
        for i, up in enumerate(path):
            p = f"{s}{i}_"
            t = up.up                                     # ConvTranspose2d weight [Cin, Cout, 2, 2]
            co = t.out_channels
            put(p + "tw", t.weight.permute(2, 3, 1, 0).reshape(4 * co, t.in_channels))
            put(p + "tb", t.bias.repeat(4))
            cb = up.conv_block
            put(p + "w1", cb.conv_1.weight)
            put(p + "b1", cb.conv_1.bias)
            put(p + "w2", cb.conv_2.weight)
            put(p + "b2", cb.conv_2.bias)
            put(p + "wi", cb.identity.weight[:, :, 0, 0])
            put(p + "bi", cb.identity.bias)
            if depth - 2 - i in TRI_PREP:
                putT(p + "t1a", cb.conv_1.weight[:, :co])
                putT(p + "t1b", cb.conv_1.weight[:, co:])
                put32(p + "tb1", cb.conv_1.bias)
                putT(p + "t2", cb.conv_2.weight)
                put32(p + "tb2", cb.conv_2.bias)
                putT(p + "tia", cb.identity.weight[:, :co])
                putT(p + "tib", cb.identity.weight[:, co:])
                put32(p + "tbp", cb.identity.bias)
    sam = net.sam12
    w, b = _pad_out(torch.cat([sam.conv1.weight, sam.conv2.weight]), torch.cat([sam.conv1.bias, sam.conv2.bias]),
                    -(-(sam.conv1.out_channels + 3) // 8) * 8)
    put("sam12_w", w)
    put("sam12_b", b)
    put("sam3_w", _pad_in(sam.conv3.weight, 8))
    put("sam3_b", sam.conv3.bias)
    w, b = _pad_out(net.last.weight, net.last.bias, 8)
    put("last_w", w)
    put("last_b", b)
    net.fw = fw.to(net.conv_01.weight.device)


def _lin(x, w, b=None):
    """1x1 conv as a matrix product on the channels-last map: x [N, C, H, W] (channels-last) -> [N, O, H, W]."""
    return F.linear(x.permute(0, 2, 3, 1), w, b).permute(0, 3, 1, 2)


def _up(x, w, b):
    """ConvTranspose2d(k=2, s=2): x [N, C, H, W] -> [N, O, 2H, 2W] as one product and a pixel shuffle."""
    n, _, h, wd = x.shape
    o = w.shape[0] // 4
    y = F.linear(x.permute(0, 2, 3, 1), w, b).view(n, h, wd, 2, 2, o)
    return y.permute(0, 1, 3, 2, 4, 5).reshape(n, 2 * h, 2 * wd, o).permute(0, 3, 1, 2)


def _hin(t, g, b, eps=1e-5):
    c = t.shape[1] // 2
    a = t[:, :c].float()
    var, mean = torch.var_mean(a, dim=(2, 3), keepdim=True, correction=0)
    a = (a - mean) * torch.rsqrt(var + eps) * g.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)
    return torch.cat([a.to(t.dtype), t[:, c:]], 1)


def _mc(xs, ws, ks, npre, act, b_pre, b_post=None):
    return T.mconv(xs, ws, ks, npre, act, b_pre, b_post, None)


def _block(fw, p, x, hin, down, extra=None):
    """UNetConvBlock in torch ops: x -> out (and its downsampled copy)."""
    g = fw.__getattr__
    out = F.conv2d(x, g(p + "w1"), g(p + "b1"), 1, 1)
    if hin:
        out = _hin(out, g(p + "ng"), g(p + "nb"))
    out = F.leaky_relu(out, SLOPE)
    out = F.leaky_relu(F.conv2d(out, g(p + "w2"), g(p + "b2"), 1, 1), SLOPE)
    out = out + _lin(x, g(p + "wi"), g(p + "bi"))
    if extra is not None:
        out = out + extra
    if down:
        return F.conv2d(out, g(p + "wd"), None, 2, 1), out
    return out


def _block_t(fw, p, x, down, enc=None, dec=None):
    """UNetConvBlock in two Triton kernels (stage 2: with csff_enc(enc) + csff_dec(dec) in the second)."""
    g = fw.__getattr__
    r = _mc([x], [g(p + "t1")], [3], 1, True, g(p + "tb1"))
    xs, ws, ks = [r, x], [g(p + "t2"), g(p + "ti")], [3, 1]
    if enc is not None:
        xs, ws, ks = xs + [enc, dec], ws + [g(p + "tce"), g(p + "tcd")], ks + [3, 3]
    out = _mc(xs, ws, ks, 1, True, g(p + "tb2"), g(p + "tbp"))
    if down:
        return F.conv2d(out, g(p + "wd"), None, 2, 1), out
    return out


def _upblock(fw, p, x, bridge, tri):
    g = fw.__getattr__
    u = _up(x, g(p + "tw"), g(p + "tb"))
    if not tri:
        return _block(fw, p, torch.cat([u, bridge], 1), False, False)
    u = u.contiguous(memory_format=CL)
    r = _mc([u, bridge], [g(p + "t1a"), g(p + "t1b")], [3, 3], 2, True, g(p + "tb1"))
    return _mc([r, u, bridge], [g(p + "t2"), g(p + "tia"), g(p + "tib")], [3, 1, 1], 1, True, g(p + "tb2"),
               g(p + "tbp"))


def forward(net, x):
    """x [N, 3, H, W] float, H and W multiples of 16 -> the stage-2 output (float32)."""
    fw, depth = net.fw, net.depth
    g = fw.__getattr__
    hin = [net.down_path_1[i].use_HIN for i in range(depth)]
    tl_ = set(net.tri_levels) if (T.AVAILABLE and x.is_cuda) else set()
    tri = [i in tl_ and i in TRI_PREP and not hin[i] for i in range(depth)]
    img = x.to(torch.float16)
    wf = fw.img_b.shape[0] // 2
    if tri[0]:
        first = _mc([F.pad(img, (0, 0, 0, 0, 0, 13)).contiguous(memory_format=CL)], [fw.img_t], [3], 1, False,
                    fw.img_tb)
    else:
        first = F.conv2d(F.pad(img, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=CL), fw.img_w, fw.img_b, 1, 1)
    f0, c02 = first[:, :wf], first[:, wf:]
    # stage 1 encoder
    encs = []
    h = f0
    for i in range(depth):
        down = i + 1 < depth
        if tri[i]:
            r = _block_t(fw, f"e{i}_", h, down)
        else:
            r = _block(fw, f"e{i}_", h.contiguous(memory_format=CL), hin[i], down)
        if down:
            h, skip = r
            encs.append(skip)
        else:
            h = r
    # stage 1 decoder; at torch levels the stage-1 skips also give csff_enc of stage 2
    csff = [None] * (depth - 1)
    decs = []
    for i in range(depth - 1):
        j = depth - 2 - i
        c = encs[j].shape[1]
        if tri[j]:
            bridge = _mc([encs[j]], [g(f"s1_{i}_t")], [3], 1, False, g(f"s1_{i}_tb"))
        else:
            sc = F.conv2d(encs[j], g(f"s1_{i}_w"), g(f"s1_{i}_b"), 1, 1)
            bridge, csff[j] = sc[:, :c], sc[:, c:]
        h = _upblock(fw, f"u{i}_", h, bridge, tri[j])
        decs.append(h)
    # SAM
    s = F.conv2d(h, fw.sam12_w, fw.sam12_b, 1, 1)
    c = h.shape[1]
    simg = F.pad(s[:, c:c + 3] + img, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=CL)   # conv2 + image, 8 ch
    sam = s[:, :c] * torch.sigmoid(F.conv2d(simg, fw.sam3_w, fw.sam3_b, 1, 1)) + h
    h = (c02 + _lin(sam, fw.cat12_w)).contiguous(memory_format=CL)
    # stage 2 encoder
    blocks = []
    for i in range(depth):
        down = i + 1 < depth
        if down:
            dec = decs[-i - 1]
            if tri[i]:
                h, skip = _block_t(fw, f"d{i}_", h, True, encs[i], dec)
            else:
                extra = csff[i] + F.conv2d(dec, g(f"d{i}_wcd"), g(f"d{i}_bcd"), 1, 1)
                h, skip = _block(fw, f"d{i}_", h, hin[i], True, extra=extra)
            blocks.append(skip)
        else:
            h = _block(fw, f"d{i}_", h, hin[i], False)
    for i in range(depth - 1):
        j = depth - 2 - i
        if tri[j]:
            b = _mc([blocks[j]], [g(f"s2_{i}_t")], [3], 1, False, g(f"s2_{i}_tb"))
        else:
            b = F.conv2d(blocks[j], g(f"s2_{i}_w"), g(f"s2_{i}_b"), 1, 1)
        h = _upblock(fw, f"v{i}_", h, b, tri[j])
    return F.conv2d(h, fw.last_w, fw.last_b, 1, 1)[:, :3].float() + x.float()
