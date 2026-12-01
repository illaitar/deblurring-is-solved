"""dbisf fast path of SIUN (SIUN(fast=True)): the same state dict and weight names as dbis, inference only.

prepare(net) (run after load_state_dict) keeps for every conv a float32 and a float16 copy of its weights in channels-last
layout as non-persistent attributes, so the forward does no autocast weight casts. The forward then runs:
  - stride-1 'same' convs as F.conv2d(padding=k // 2) (TF 'same' padding is symmetric for odd k and stride 1: exact), the
    stride-2 5x5 convs with the TF padding (1 top / left, 2 bottom / right) as before;
  - Conv2DTranspose(5, 2, 'same') as one 3x3 conv with 4 x Cout outputs and a pixel shuffle (cfg deconv="sp": the four
    phases of the stride-2 transposed conv, exact algebra, 36 / 25 of the MACs in one dense conv), or (deconv="t") as
    conv_transpose2d(padding=1) cut to 2H x 2W (the same taps, the crop of 1 at the top / left done by the padding);
  - in float16, the 3x3 convs with up to cfg["triton"] output channels (ResBlocks, the global fusion) in a Triton
    kernel (triton_conv.py) with the bias, ReLU and residual add in its epilogue, and
    (cfg rdb="buf") each residual dense block in one channel buffer: every dense conv reads the channel prefix and writes
    its 32 channels in place, so the block has no concatenation copies;
  - the Gaussian pyramid of the input in float32 (tfops.gauss_reduce), the networks in float16 (or float32 when
    autocast is off) channels-last.
"""
import torch
import torch.nn.functional as F

from . import triton_conv as TC
from .tfops import depth_to_space, gauss_reduce, tf_same_pad

DEFAULT_CFG = {"deconv": "sp", "rdb": "buf", "triton": 32}
DTYPES = (torch.float32, torch.float16)
CL = torch.channels_last


def _sp_weight(wt, bias):
    """Conv2DTranspose(5, 2, 'same') kernel [Cin, Cout, 5, 5] -> 3x3 conv [4 Cout, Cin, 3, 3] + bias whose output,
    pixel-shuffled by 2, is the transposed conv: output row 2i + a takes input row i + dj with tap a + 1 - 2 dj."""
    cin, cout = wt.shape[:2]
    sp = wt.new_zeros(cout, 2, 2, cin, 3, 3)             # [Cout, a, b, Cin, dj, dl]: pixel_shuffle channel c*4+a*2+b
    for a in range(2):
        for dj in (-1, 0, 1):
            t = a + 1 - 2 * dj
            if not 0 <= t <= 4:
                continue
            for b in range(2):
                for dl in (-1, 0, 1):
                    u = b + 1 - 2 * dl
                    if 0 <= u <= 4:
                        sp[:, a, b, :, dj + 1, dl + 1] = wt[:, :, t, u].t()
    return sp.reshape(cout * 4, cin, 3, 3), bias.repeat_interleave(4)


def _tri(m, w, b, tmax):
    """Triton weights of a 3x3 stride-1 conv [Cout, Cin, 3, 3] with at most tmax output channels (else None)."""
    co, ci = w.shape[:2]
    if not TC.AVAILABLE or w.shape[-1] != 3 or ci % 32 or co % 32 or co > tmax or (co > 128 and co % 128):
        return None
    return TC.weight(w), (b if b is not None else w.new_zeros(co)).float().contiguous()


@torch.no_grad()
def prepare(net):
    cfg = net.fast_cfg
    for m in net.convs.values():
        object.__setattr__(m, "_fast", {dt: (m.weight.detach().to(dt).contiguous(memory_format=CL),
                                             None if m.bias is None else m.bias.detach().to(dt).contiguous())
                                        for dt in DTYPES})
        tri = None
        if m.stride[0] == 1:
            dense = any(m is d for blk in net.rdb for d in blk.dense) and cfg["rdb"] == "buf"
            tri = _tri(m, m.weight.detach().float(), None if m.bias is None else m.bias.detach(),
                       max(cfg["triton"], 32) if dense else cfg["triton"])
        object.__setattr__(m, "_tri", tri)
    for m in net.deconvs.values():
        sp, spb = _sp_weight(m.weight.detach().float(), m.bias.detach().float())
        object.__setattr__(m, "_fast", {dt: (m.weight.detach().to(dt).contiguous(memory_format=CL),
                                             m.bias.detach().to(dt).contiguous()) for dt in DTYPES})
        object.__setattr__(m, "_fast_sp", {dt: (sp.to(dt).contiguous(memory_format=CL), spb.to(dt).contiguous())
                                           for dt in DTYPES})
        object.__setattr__(m, "_tri", _tri(m, sp, spb, cfg["triton"]))


def _conv_t(tri, x, dt, relu, res):
    """The Triton conv when it applies (float16 on the GPU), else None."""
    if tri is None or dt != torch.float16 or not TC.usable(x):
        return None
    return TC.conv3x3(x, tri[0], tri[1], res, relu, tri[0].shape[0] // 9)


def conv(m, x, dt, relu=False, res=None):
    y = _conv_t(m._tri, x, dt, relu, res)
    if y is not None:
        return y
    w, b = m._fast[dt]
    k, s = m.kernel_size[0], m.stride[0]
    if s == 1:
        y = F.conv2d(x, w, b, padding=k // 2)
    else:
        y = F.conv2d(tf_same_pad(x, k, s), w, b, stride=s)
    if relu:
        y = torch.relu(y)
    return y if res is None else y + res


def deconv_relu(m, x, dt, cfg):
    """relu(Conv2DTranspose(5, 2, 'same')(x)) (the ReLU commutes with the pixel shuffle)."""
    if cfg["deconv"] == "sp":
        y = _conv_t(m._tri, x, dt, True, None)
        if y is None:
            w, b = m._fast_sp[dt]
            y = torch.relu(F.conv2d(x, w, b, padding=1))
        return F.pixel_shuffle(y, 2)
    w, b = m._fast[dt]
    h, wd = x.shape[-2:]
    return torch.relu(F.conv_transpose2d(x, w, b, stride=2, padding=1)[..., :2 * h, :2 * wd])


def res(blocks, x, dt):
    for blk in blocks:
        x = conv(blk.b, conv(blk.a, x, dt, relu=True), dt, res=x)
    return x


def enc(u, x, dt):
    feats = []
    for k in ("e32", "e64", "e128"):
        c, rb = u[k]
        x = res(rb, conv(c, x, dt, relu=True), dt)
        feats.append(x)
    return feats


def dec(u, feats, dt, cfg):
    e32, e64, e128 = feats
    rb, dc = u["d64"]
    d64 = deconv_relu(dc, res(rb, e128, dt), dt, cfg) + e64
    rb, dc = u["d32"]
    d32 = deconv_relu(dc, res(rb, d64, dt), dt, cfg) + e32
    if "out" in u:
        rb, c = u["out"]
        return torch.tanh(conv(c, res(rb, d32, dt), dt)) / 2 + 0.5
    return d32


def rdb(blk, f, dt, cfg):
    s = f
    if cfg["rdb"] == "buf" and dt == torch.float16 and TC.usable(f) and all(m._tri is not None for m in blk.dense):
        n, c, h, w = f.shape
        buf = torch.empty(n, c * 7, h, w, device=f.device, dtype=dt, memory_format=CL)
        buf[:, :c] = f
        for i, m in enumerate(blk.dense):
            TC.conv3x3_into(buf, m._tri[0], m._tri[1], c + 32 * i, c + 32 * i)
        return conv(blk.fuse, buf, dt, res=s)
    for m in blk.dense:
        f = torch.cat([f, conv(m, f, dt, relu=True)], 1)
    return conv(blk.fuse, f, dt, res=s)


def step(net, small, up, dt):
    cfg = net.fast_cfg
    f_ = conv(net.conv1, small, dt)
    f = dec(net.unet1, enc(net.unet1, f_, dt), dt, cfg)
    feats = []
    for blk in net.rdb:
        f = rdb(blk, f, dt, cfg)
        feats.append(f)
    fdf = conv(net.fgf, conv(net.fdlf, torch.cat(feats, 1), dt), dt, res=f_)
    d3 = torch.tanh(conv(net.d3, depth_to_space(conv(net.us, fdf, dt)), dt)) / 2 + 0.5
    return dec(net.unet2, enc(net.unet2, torch.cat([up, d3], 1), dt), dt, cfg)


def forward(net, x):
    h, w = x.shape[-2:]
    dev = x.device.type
    dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
    with torch.autocast(dev, enabled=False):
        xp = F.pad(x.float(), (0, -w % net.mult, 0, -h % net.mult), mode="replicate")
        pyr = [xp]
        for _ in range(net.iters):
            pyr.append(gauss_reduce(pyr[-1]))
        pyr = [p.to(dt).contiguous(memory_format=CL) for p in pyr]
        gen = pyr[net.iters]
        for i in range(net.iters, 0, -1):
            gen = step(net, torch.cat([pyr[i], gen], 1), pyr[i - 1], dt)
        return gen[..., :h, :w].float()
