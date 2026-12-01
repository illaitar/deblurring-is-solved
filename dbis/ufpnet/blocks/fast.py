"""The dbisf path of UFPNet (UFPNet(fast=True)): the same state dict as dbis, inference only, with tensors derived once
after loading (prepare_fast) and kept outside the state dict.

What differs from the dbis forward (all exact algebra except the TLC cells and float16 rounding):
- LayerNorm scale and shift folded into the next 1x1 conv (conv1, conv4), beta and gamma into conv3 and conv5.
- The 361 kernel channels kept in the order [even indices, odd indices] everywhere: the code conv's output channels,
  the flow, the kernel attention's input conv and the kernel down-sampling convs are permuted once in their weights.
  The flow's masked couplings then work on two contiguous halves: the first linear layers of s and t take only the
  kept half (the mask folded into the weights) and are merged into one product, the hidden layers into one
  block-diagonal product, and the last layers give only the changed half. The batch norms are per-feature affines.
- The per-pixel kernel map is the flow's output [B, H, W, 361] viewed as a channels_last [B, 361, H, W]: no permute.
- The last kernel down-sampling (after the third stage, whose output no block reads) is not computed.
- TLC (tlc=True): the window mean on a map pooled into cells and the attention's 1x1 conv applied before the bilinear
  upsampling, as dbisf-NAFNet-64 (nafnet/blocks/nafblock.py cell()).
- Weights in float16 channels_last copies; normalisation statistics, softmax, the code normalisation and the flow's
  state in float32 (as autocast computes them in dbis).
The kernel estimation draws Gaussian noise as the authors' does (different draws than dbis for the same seed).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CL = torch.channels_last
USE_TRITON = True          # the fused Triton kernel of the kernel estimation (fp16 on CUDA); False: torch ops
TRITON_CFG = (32, 16, False)   # rows per program, warps, float16 flow state (swept in prof3/prof4)
NOISE = True               # False only for tests: the code noise switched off (as randn_like -> zeros)


def cell(k, h, w):
    """Cell size: the largest of 8, 4, 2 that divides the map and keeps at least 12 cells per window; 1 = exact."""
    return next((r for r in (8, 4, 2) if k // r >= 12 and h % r == 0 and w % r == 0), 1)


def window_mean(x, k):
    h, w = x.shape[-2:]
    k1, k2 = min(h, k), min(w, k)
    s = F.pad(x.cumsum(-1).cumsum_(-2), (1, 0, 1, 0))
    out = (s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]) / (k1 * k2)
    return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


def prepare_fast(net, dtype=torch.float16):
    """Derive the fast tensors from the loaded weights of net (on its device) into net._fw (not in the state dict)."""
    from .nafblock import NAFBlock
    dev = next(net.parameters()).device
    mods = dict(net.named_modules())
    w = {}
    for n, m in mods.items():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            w[n] = [m.weight.detach().double(), None if m.bias is None else m.bias.detach().double()]
    for n, m in mods.items():
        if isinstance(m, NAFBlock):
            for nm, cv in (("norm1", "conv1"), ("norm2", "conv4")):
                g, b = getattr(m, nm).weight.detach().double(), getattr(m, nm).bias.detach().double()
                wt, c = w[f"{n}.{cv}"]
                w[f"{n}.{cv}"] = [wt * g.view(1, -1, 1, 1), c + wt[:, :, 0, 0] @ b]
            for sc, cv in (("beta", "conv3"), ("gamma", "conv5")):
                s = getattr(m, sc).detach().double().reshape(-1)
                wt, c = w[f"{n}.{cv}"]
                w[f"{n}.{cv}"] = [wt * s.view(-1, 1, 1, 1), c * s]
    ks2 = net.kernel_size ** 2
    q = torch.cat([torch.arange(0, ks2, 2), torch.arange(1, ks2, 2)]).to(dev)
    ne = (ks2 + 1) // 2
    wt, c = w["kernel_extra.Conv_tail.mean.2"]
    w["kernel_extra.Conv_tail.mean.2"] = [wt[q], c[q]]
    for s, enc in enumerate(net.encoders):
        if len(enc) == 1:
            n = f"encoders.{s}.0.kernel_atttion.conv_kernel.0"
            w[n][0] = w[n][0][:, q]
            n = f"kernel_down.{s}"
            w[n] = [w[n][0][q][:, q], w[n][1][q]]
    kd = -(-ks2 // 8) * 8            # kernel channels padded to a multiple of 8 (cuDNN pads 361 on every call)
    for n in ("kernel_extra.Conv_tail.mean.2", "kernel_extra.Conv_tail.var.2"):
        wt, c = w[n]
        w[n] = [F.pad(wt, (0, 0, 0, 0, 0, 0, 0, kd - ks2)), F.pad(c, (0, kd - ks2))]
    for s, enc in enumerate(net.encoders):
        if len(enc) == 1:
            n = f"encoders.{s}.0.kernel_atttion.conv_kernel.0"
            w[n][0] = F.pad(w[n][0], (0, 0, 0, 0, 0, kd - ks2))
            n = f"kernel_down.{s}"
            w[n] = [F.pad(w[n][0], (0, 0, 0, 0, 0, kd - ks2, 0, kd - ks2)), F.pad(w[n][1], (0, kd - ks2))]
    fw = {"dtype": dtype, "ne": ne, "device": dev, "ks2": ks2, "kd": kd}
    for n, (wt, c) in w.items():
        m = mods[n]
        fw[n] = (wt.to(dtype).contiguous(memory_format=CL), None if c is None else c.to(dtype), m.stride, m.padding,
                 m.dilation, m.groups)
    for n, m in mods.items():
        if isinstance(m, NAFBlock):
            fw[f"{n}.k"] = m.sca[0].k
    # the flow: couplings and batch norms in the order the inverse runs them
    flow = []
    idx = {0: torch.arange(0, ks2, 2, device=dev), 1: torch.arange(1, ks2, 2, device=dev)}
    for i, m in reversed(list(enumerate(net.flow.net))):
        if hasattr(m, "s_net"):
            p = int(m.mask[1].item() == 1.0)                    # parity: kept coordinates are idx % 2 == p
            kept, chg = idx[p], idx[1 - p]
            s, t = m.s_net, m.t_net
            w1 = torch.cat([s[0].weight[:, kept], t[0].weight[:, kept]]).double()
            b1 = torch.cat([s[0].bias, t[0].bias]).double()
            hd = s[2].weight.shape[0]
            w2 = torch.zeros(2 * hd, 2 * hd, dtype=torch.float64, device=dev)
            w2[:hd, :hd], w2[hd:, hd:] = s[2].weight, t[2].weight
            b2 = torch.cat([s[2].bias, t[2].bias]).double()
            nc = chg.numel()
            w3 = torch.zeros(2 * nc, 2 * hd, dtype=torch.float64, device=dev)
            w3[:nc, :hd], w3[nc:, hd:] = s[4].weight[chg], t[4].weight[chg]
            b3 = torch.cat([s[4].bias[chg], t[4].bias[chg]]).double()
            flow.append(("c", p, hd, nc, w1.t().to(dtype).contiguous(), b1.to(dtype), w2.t().to(dtype).contiguous(),
                         b2.to(dtype), w3.t().to(dtype).contiguous(), b3.to(dtype)))
        else:
            a = torch.exp(-m.log_gamma.double()) * torch.sqrt(m.running_var.double() + m.eps)
            b = m.running_mean.double() - m.beta.double() * a
            a, b = a[q].float(), b[q].float()
            flow.append(("b", a[:ne], a[ne:], b[:ne], b[ne:]))
    fw["flow"] = flow
    for n, k in (("kernel_extra.Conv_tail.mean.2", "mean_bias"), ("kernel_extra.Conv_tail.var.2", "var_bias")):
        fw[k] = w[n][1].float()
    fw["triton"] = None
    if dtype == torch.float16 and dev.type == "cuda" and USE_TRITON:
        try:
            from . import triton_flow as TF
            t, par, hd = TF.pack_flow(flow, ne, ks2 - ne, dev)
            fw["triton"] = dict(t, par=par, hd=hd)
        except ImportError:
            pass
    fw["alpha"] = float(net.flow.alpha.item())
    fw["normalization"] = float(net.flow.normalization.item())
    object.__setattr__(net, "_fw", fw)


def _conv(net, n, x):
    wt, b, st, pd, dl, g = net._fw[n]
    return F.conv2d(x, wt, b, st, pd, dl, g)


def _conv_nobias(net, n, x):
    wt, b, st, pd, dl, g = net._fw[n]
    return F.conv2d(x, wt, None, st, pd, dl, g)


def _norm(x, dt):
    xf = x.float()
    mu = xf.mean(1, keepdim=True)
    var = (xf - mu).pow(2).mean(1, keepdim=True)
    return ((xf - mu) * torch.rsqrt(var + 1e-6)).to(dt)


def _attention(net, n, x, k):
    h, w = x.shape[-2:]
    if k is None or (k >= h and k >= w):
        return _conv(net, f"{n}.sca.1", x.float().mean((2, 3), keepdim=True).to(x.dtype))
    r = cell(k, h, w)
    xf = x.float()
    if r == 1:
        return _conv(net, f"{n}.sca.1", window_mean(xf, k).to(x.dtype))
    a = _conv(net, f"{n}.sca.1", window_mean(F.avg_pool2d(xf, r), k // r).to(x.dtype))
    return F.interpolate(a, scale_factor=r, mode="bilinear", align_corners=False)


def _naf(net, n, inp, xa):
    """NAFBlock with folded norms; xa is the input of the first norm (inp, or the kernel-attended features)."""
    dt = inp.dtype
    t = _conv(net, f"{n}.conv2", _conv(net, f"{n}.conv1", _norm(xa, dt)))
    a, b = t.chunk(2, 1)
    x = a * b
    k = net._fw[f"{n}.k"]
    y = inp + _conv(net, f"{n}.conv3", x * _attention(net, n, x, k))
    a, b = _conv(net, f"{n}.conv4", _norm(y, dt)).chunk(2, 1)
    return y + _conv(net, f"{n}.conv5", a * b)


def _naf_kernel(net, n, inp, kernel):
    p = f"{n}.kernel_atttion"
    x = F.gelu(_conv(net, f"{p}.conv_1.0", inp))
    kk = F.gelu(_conv(net, f"{p}.conv_kernel.2", F.gelu(_conv(net, f"{p}.conv_kernel.0", kernel))))
    att = torch.sigmoid(_conv(net, f"{p}.conv_2.0", torch.cat([x, kk], 1)))
    return _naf(net, n, inp, x * att + inp)


def _resblock(net, n, x):
    y = _conv(net, f"{n}.body.1", F.relu(x))
    return _conv(net, f"{n}.body.3", F.relu(y)) + x


def _code(net, x):
    """KernelCode -> (code logits [B, 361, H, W] in the [even, odd] channel order, var [B, H, W] float32)."""
    p = "kernel_extra"
    skips = []
    for e in ("Encoding_Block1", "Encoding_Block2"):
        x = _conv(net, f"{p}.{e}.Conv_head", x)
        s = F.relu(_resblock(net, f"{p}.{e}.ResBlock2", _resblock(net, f"{p}.{e}.ResBlock1", x)))
        skips.append(s)
        x = _conv(net, f"{p}.{e}.downsample", s)
    for i in range(0, 10, 2):
        x = F.relu(_conv(net, f"{p}.Conv_mid.body.{i}", x))
    for d, s in zip(("Decoding_Block1", "Decoding_Block2"), reversed(skips)):
        wt, b, st, pd, dl, g = net._fw[f"{p}.{d}.Conv_t"]      # 3x3, stride 2, padding 1, output_size = skip's
        op = [s.shape[-2] - (x.shape[-2] - 1) * 2 - 1, s.shape[-1] - (x.shape[-1] - 1) * 2 - 1]
        x = F.conv_transpose2d(x, wt, b, st, pd, op, g, dl)
        x = _conv(net, f"{p}.{d}.Conv_head", torch.cat([x, s], 1))
        x = F.relu(_resblock(net, f"{p}.{d}.ResBlock2", _resblock(net, f"{p}.{d}.ResBlock1", x)))
    t = f"{p}.Conv_tail"
    mean = _conv_nobias(net, f"{t}.mean.2", F.relu(_conv(net, f"{t}.mean.0", x)))
    var = _conv_nobias(net, f"{t}.var.2", F.relu(_conv(net, f"{t}.var.0", x)))
    return mean, var                                         # [B, kd, H, W] each, without their biases


def _flow(fw, u_e, u_o):
    """Inverse flow on the two halves (float32 state, float16 products)."""
    dt = fw["dtype"]
    for st in fw["flow"]:
        if st[0] == "b":
            _, ae, ao, be, bo = st
            u_e, u_o = u_e * ae + be, u_o * ao + bo
            continue
        _, p, hd, nc, w1, b1, w2, b2, w3, b3 = st
        kept, chg = (u_o, u_e) if p == 1 else (u_e, u_o)
        h = torch.addmm(b1, kept.to(dt), w1)
        h = torch.cat([torch.tanh(h[:, :hd]), torch.relu(h[:, hd:])], 1)
        h = torch.addmm(b2, h, w2)
        h = torch.cat([torch.tanh(h[:, :hd]), torch.relu(h[:, hd:])], 1)
        st_ = torch.addmm(b3, h, w3).float()
        chg = chg * torch.exp(st_[:, :nc]) + st_[:, nc:]
        u_e, u_o = (chg, u_o) if p == 1 else (u_e, chg)
    return u_e, u_o


def estimate_kernel_fast(net, x):
    """x: padded input in the fast dtype, channels_last -> kernel map [B, kd, H, W] channels_last (fast dtype),
    channels in the [even, odd] order, the kd - 361 padding channels zero."""
    fw = net._fw
    b, _, h, w = x.shape
    ks2, kd, ne = fw["ks2"], fw["kd"], fw["ne"]
    logits, vlog = _code(net, x)
    tf = fw["triton"]
    if tf is not None:
        from .triton_flow import kernel_flow
        seed = torch.randint(0, 2 ** 31 - 1, (1,), device=x.device)
        bm, warps, s16 = TRITON_CFG
        return kernel_flow(logits, vlog, fw["mean_bias"], fw["var_bias"], seed, tf["w1"], tf["b1"], tf["w2"],
                           tf["b2"], tf["w3s"], tf["b3s"], tf["w3t"], tf["b3t"], tf["bae"], tf["bbe"], tf["bao"],
                           tf["bbo"], ne, ks2 - ne, tf["hd"], tf["par"], fw["alpha"], fw["normalization"], bm, warps,
                           NOISE, s16)
    lg = logits.permute(0, 2, 3, 1)[..., :ks2].float() + fw["mean_bias"][:ks2]
    code = torch.softmax(lg, -1).reshape(b * h * w, -1)
    v = torch.sigmoid(vlog.permute(0, 2, 3, 1)[..., :ks2] + fw["var_bias"][:ks2].to(vlog.dtype))
    v = v.mean(-1, dtype=torch.float32).reshape(-1, 1)
    mu = code.mean(1, keepdim=True)
    sd = code.std(1, keepdim=True)
    code = (code - mu) / sd * torch.sqrt(1 - v.square()) + torch.randn_like(code) * v
    u_e, u_o = _flow(fw, code[:, :ne], code[:, ne:])
    k = torch.cat([u_e, u_o], 1)
    a = fw["alpha"]
    k = (torch.sigmoid(k) - a) / (1 - 2 * a) * fw["normalization"]
    k = F.pad(k.to(fw["dtype"]), (0, kd - ks2))
    return k.view(b, h, w, kd).permute(0, 3, 1, 2)


def ensure_fast(net, device, dtype):
    """Derive the fast tensors for this device and dtype unless they are there (eager, before a compiled call)."""
    fw = getattr(net, "_fw", None)
    if fw is None or fw["dtype"] != dtype or fw["device"] != torch.device(device):
        with torch.no_grad():
            prepare_fast(net, dtype)


def forward_fast(net, inp):
    """inp [B, 3, H, W] in [0, 1] -> [B, 3, H, W] float32 (the dbis forward, fast path): float16 under autocast
    (precision "fp16"), float32 otherwise."""
    dev = inp.device.type
    dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
    with torch.autocast(dev, enabled=False):
        if not torch.compiler.is_compiling():
            ensure_fast(net, inp.device, dt)
        fw = net._fw
        h, w = inp.shape[-2:]
        x0 = net.pad(inp.float())
        xin = x0.to(dt).contiguous(memory_format=CL)
        kernel = estimate_kernel_fast(net, xin)
        x = _conv(net, "intro", xin)
        last_k = max(s for s, enc in enumerate(net.encoders) if len(enc) == 1)
        feats = []
        for s, enc in enumerate(net.encoders):
            if len(enc) == 1:
                x = _naf_kernel(net, f"encoders.{s}.0", x, kernel)
                if s < last_k:
                    kernel = _conv(net, f"kernel_down.{s}", kernel)
            else:
                for j in range(len(enc)):
                    x = _naf(net, f"encoders.{s}.{j}", x, x)
            feats.append(x)
            x = _conv(net, f"downs.{s}", x)
        for j in range(len(net.middle_blks)):
            x = _naf(net, f"middle_blks.{j}", x, x)
        for i, skip in enumerate(reversed(feats)):
            x = F.pixel_shuffle(_conv(net, f"ups.{i}.0", x), 2) + skip
            for j in range(len(net.decoders[i])):
                x = _naf(net, f"decoders.{i}.{j}", x, x)
        out = _conv(net, "ending", x).float() + x0
        return torch.clamp(out, 0.0, 1.0)[..., :h, :w]
