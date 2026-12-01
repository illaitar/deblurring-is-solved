"""dbisf-AdaRevD / dbisf-RevD: the fast inference path of AdaRevD (net.fast = True), the same weights and modules as
dbis, other kernels. Called by AdaRevD.forward when fast; dbis (fast=False) never enters this file.

What differs from the dbis path (each measured, see report_dbisf.json of the port):
  * float16 under autocast everywhere except: the rFFT branches of the decoders (cuFFT has no float16 for sizes that
    are not powers of two, and the DC term of a 720p map overflows float16), the normalisation statistics, the softmax
    and standardisation of the kernel code and the normalising flow (float32).
  * the flow (FKP, 5 masked couplings + batch norms) on the [H*W, 361] code in one pass per coupling: the batch norms
    are affine maps, the mask is folded into the first linear layers, the s and t nets share one first matmul.
  * the kernel-code map and the per-pixel kernels stay in the pixel-major layout the convolutions want (channels_last):
    the authors' reshape / permute pairs become views.
  * TLC (AdaRevD-Btiled's encoder): the window mean on a map pooled into r x r cells, the attention's 1x1 conv there,
    then bilinear upsampling (as dbisf-NAFNet-64).
  * the adaptive exit without index_put: whole frame = one patch, so the classifier's exit is a Python int and the
    sub-decoders run on the full maps; tiled: patches sorted by exit, every sub-decoder runs on a prefix of the batch.
  * the patch blending of the tiled preset as one precomputed weight map per shape.
"""
import os

import torch
import torch.nn.functional as F

from .blocks.kernel_prior import FlowBatchNorm, LinearMaskedCoupling


def _ac_off():
    return torch.autocast("cuda", enabled=False)


def ln(x, norm, eps=1e-6):
    """LayerNorm2d over channels with float32 statistics, output in x's dtype."""
    xf = x.float()
    mu = xf.mean(1, keepdim=True)
    d = xf - mu
    var = d.pow(2).mean(1, keepdim=True)
    y = d * torch.rsqrt(var + eps) * norm.weight.view(1, -1, 1, 1) + norm.bias.view(1, -1, 1, 1)
    return y.to(x.dtype)


def ln_last(x, norm):
    """The decoders' channel LayerNorm (WithBias, eps 1e-5) on [B, C, H, W]."""
    return ln(x, norm.body, eps=1e-5)


# ------------------------------------------------------------------------------------------------ TLC window mean
def _window_mean(x, k):
    h, w = x.shape[-2:]
    k1, k2 = min(h, k), min(w, k)
    s = F.pad(x.cumsum(-1).cumsum_(-2), (1, 0, 1, 0))
    out = (s[..., k1:, k2:] + s[..., :-k1, :-k2] - s[..., :-k1, k2:] - s[..., k1:, :-k2]) / (k1 * k2)
    return F.pad(out, ((k2 - 1) // 2, k2 // 2, (k1 - 1) // 2, k1 // 2), mode="replicate")


def _cell(k, h, w):
    return next((r for r in (8, 4, 2) if k // r >= 12 and h % r == 0 and w % r == 0), 1)


def sca(seq, x):
    """seq = NAFBlock.sca (WindowMean, Conv2d 1x1)."""
    k, conv = seq[0].window, seq[1]
    h, w = x.shape[-2:]
    if k is None or (k >= h and k >= w):
        return conv(F.adaptive_avg_pool2d(x, 1))
    r = _cell(k, h, w)
    xf = x.float()
    if r == 1:
        return conv(_window_mean(xf, k))
    a = conv(_window_mean(F.avg_pool2d(xf, r), k // r))
    return F.interpolate(a, scale_factor=r, mode="bilinear", align_corners=False)


def naf(blk, inp, x):
    """NAFBlock._body(inp, x)."""
    t = blk.conv2(blk.conv1(ln(x, blk.norm1)))
    a, b = t.chunk(2, 1)
    t = a * b
    t = blk.conv3(t * sca(blk.sca, t))
    y = inp + t * blk.beta
    a, b = blk.conv4(ln(y, blk.norm2)).chunk(2, 1)
    return y + blk.conv5(a * b) * blk.gamma


# ------------------------------------------------------------------------------------------------ decoders
FFT16 = os.environ.get("DBISF_FFT16", "1") == "1"   # the two 1x1 convs of the FFT branches in float16 (scaled)


def fft_branch(m, x):
    """FFTConv: rFFT and inverse in float32 (cuFFT). Its 1x1 convs: float32, or (FFT16, under autocast) float16 on
    rescaled spectra: the first on the spectrum / (H W) (the DC term becomes the mean, nothing overflows), the scale
    put back in float32 before the GELU; the second on the GELU output / sqrt(H W), its output / sqrt(H W) and bias
    / (H W) in float32, then the inverse without scaling (norm "forward"). The scales ride on the elementwise kernels
    around the convs (no extra passes); the same function as the authors' (linear maps commute with the scales).
    Returns float32."""
    h, w = x.shape[-2:]
    half = FFT16 and torch.is_autocast_enabled()
    with _ac_off():
        y = torch.view_as_real(torch.fft.rfft2(x.float(), norm="backward"))
        z = torch.cat([y[..., 0], y[..., 1]], dim=1)
        c1, c2 = m.complex_conv1, m.complex_conv2
        if half:
            s = float(h * w)
            r = s ** -0.5
            g = F.gelu(F.conv2d((z * (1.0 / s)).half(), c1.weight.half()).float() * s + c1.bias.view(1, -1, 1, 1))
            o = F.conv2d((g * r).half(), c2.weight.half()).float() * r + (c2.bias * (1.0 / s)).view(1, -1, 1, 1)
        else:
            o = c2(F.gelu(c1(z)))
        o = torch.stack(o.chunk(2, dim=1), dim=-1)
        return torch.fft.irfft2(torch.view_as_complex(o.contiguous()), s=(h, w), norm="forward" if half else "backward")


def fcnaf(blk, inp):
    x_ = ln(inp, blk.norm1)
    t = blk.conv2(blk.conv1(x_))
    a, b = t.chunk(2, 1)
    t = a * b
    t = blk.conv3(t * blk.sca(F.adaptive_avg_pool2d(t, 1)))
    t = (t + fft_branch(blk.fft_block1, x_)).to(inp.dtype)
    y = inp + t * blk.beta
    x = ln(y, blk.norm2)
    a, b = blk.conv4(x).chunk(2, 1)
    t = (fft_branch(blk.fft_block2, x) + blk.conv5(a * b)).to(y.dtype)
    return y + t * blk.gamma


def level(lv, x, c):
    """LevelDecoder: fusion (down of the finer map + up of the coarser) then its FCNAFBlocks."""
    f = lv.fusion
    if f.level == 3:
        z = f.up(x)
    else:
        z = ln_last(f.down[0](c), f.down[1]) + f.up(x)
    for blk in lv.blocks:
        z = fcnaf(blk, z)
    return z


def subdecoder(d, e4, e3, e2, e1, e0, clamp):
    a = [d.alpha0, d.alpha1, d.alpha2, d.alpha3]
    if clamp:
        a = [d._clamp(t) for t in a]
    e3 = a[0] * e3 + level(d.level0, e4, e2)
    e2 = a[1] * e2 + level(d.level1, e3, e1)
    e1 = a[2] * e1 + level(d.level2, e2, e0)
    e0 = a[3] * e0 + level(d.level3, e1, None)
    return e3, e2, e1, e0


# ------------------------------------------------------------------------------------------------ encoder
def flow_tables(prior):
    """Per flow module (in the order sample() applies them, i.e. reversed): ("bn", a, b) with x = a * y + b, or
    ("cp", mask, W1 [50, D] (mask folded, s and t first layers stacked), b1, s2, t2, s3, t3)."""
    out = []
    for m in reversed(prior.net):
        if isinstance(m, FlowBatchNorm):
            sc = torch.exp(-m.log_gamma) * torch.sqrt(m.running_var + m.eps)
            out.append(("bn", sc, m.running_mean - m.beta * sc))
        else:
            assert isinstance(m, LinearMaskedCoupling)
            s, t = m.s_net, m.t_net
            w1 = torch.cat([s[0].weight, t[0].weight], 0) * m.mask.view(1, -1)
            b1 = torch.cat([s[0].bias, t[0].bias], 0)
            out.append(("cp", m.mask, w1, b1, s[2], t[2], s[4], t[4]))
    return out


KP = os.environ.get("DBISF_KP", "triton")        # kernel code + flow: one Triton kernel (kprior_triton.py) or torch
FLOW = os.environ.get("DBISF_FLOW", "fp16")       # precision of the flow's matrix products (elementwise in float32)


def _lin(x, w, b):
    if FLOW == "fp16":
        return F.linear(x.half(), w.half(), b.half()).float()
    return F.linear(x, w, b)


def flow_sample(prior, tables, u):
    """KernelPrior.sample on u [N, D] float32 -> [N, D] kernels (flattened k x k)."""
    with _ac_off():
        for tb in tables:
            if tb[0] == "bn":
                u = torch.addcmul(tb[2], u, tb[1])
            else:
                _, mask, w1, b1, s2, t2, s3, t3 = tb
                h = _lin(u, w1, b1)
                hs, ht = h.chunk(2, 1)
                hs = torch.tanh(_lin(torch.tanh(hs), s2.weight, s2.bias))
                ht = torch.relu(_lin(torch.relu(ht), t2.weight, t2.bias))
                log_s, t = _lin(hs, s3.weight, s3.bias), _lin(ht, t3.weight, t3.bias)
                u = u * mask + (1 - mask) * (u * log_s.exp() + t)
        a = prior.alpha
        return ((torch.sigmoid(u) - a) / (1 - 2 * a)) * prior.normalization


def pad_tables(enc, dp):
    """Zero-padded copies of the convs that touch the k*k-channel kernel maps, so that they have dp (a multiple of 8)
    channels: the code head's two output convs (extra filters, sliced off), the kernel convs of the kernel attentions
    and kernel_down (extra input channels with zero weights; kernel_down also extra zero filters)."""
    def pad(w, o=None, i=None):
        o, i = o or w.shape[0], i or w.shape[1]
        out = w.new_zeros((o, i) + tuple(w.shape[2:]))
        out[:w.shape[0], :w.shape[1]] = w
        return out

    def padb(b, o):
        out = b.new_zeros(o)
        out[:b.shape[0]] = b
        return out
    t = enc.kernel_extra.Conv_tail
    p = {"dp": dp,
         "mean": (pad(t.mean[2].weight, o=dp), padb(t.mean[2].bias, dp)),
         "var": (pad(t.var[2].weight, o=dp), padb(t.var[2].bias, dp)),
         "katt": [pad(e[0].kernel_atttion.conv_kernel[0].weight, i=dp) for e in list(enc.encoders)[:3]],
         "down": [(pad(c.weight, o=dp, i=dp), padb(c.bias, dp)) for c in enc.kernel_down]}
    if KP == "triton":
        from . import kprior_triton as KT
        p["tri"] = KT.tables(enc.flow, t.mean[2].weight.device)
    return p


def code_head(kc, x):
    """KernelCode's convolutions: -> logits and var logits [B, DP, H, W] (DP padded channels, before softmax / sigmoid)."""
    y, skip1 = kc.Encoding_Block1(x)
    y, skip2 = kc.Encoding_Block2(y)
    y = kc.Decoding_Block2(kc.Decoding_Block1(kc.Conv_mid(y), skip2), skip1)
    return y


def kernel_code(kc, x, pads):
    """KernelCode up to the code: -> code [N, D] float32 (softmax, standardised, noised)."""
    y, skip1 = kc.Encoding_Block1(x)
    y, skip2 = kc.Encoding_Block2(y)
    y = kc.Decoding_Block2(kc.Decoding_Block1(kc.Conv_mid(y), skip2), skip1)
    t = kc.Conv_tail
    d = kc.kernel_size ** 2
    logits = F.conv2d(t.mean[1](t.mean[0](y)), *pads["mean"], padding=1)[:, :d]          # [B, D, H, W]
    v = torch.sigmoid(F.conv2d(t.var[1](t.var[0](y)), *pads["var"], padding=1)[:, :d])
    b, _, h, w = logits.shape
    with _ac_off():
        var = v.float().mean(1, keepdim=True).permute(0, 2, 3, 1).reshape(b * h * w, 1)
        code = torch.softmax(logits.float().permute(0, 2, 3, 1).reshape(b * h * w, d), dim=1)
        code = (code - code.mean(1, keepdim=True)) / code.std(1, keepdim=True)
        noise = torch.randn(code.shape, device=code.device, dtype=code.dtype)
        code = code * torch.sqrt(1 - var * var) + noise * var
    return code


def kernel_att(ka, inp, kernel, wk):
    """KernelAttention with the padded kernel conv wk."""
    x = ka.conv_1(inp)
    ck = ka.conv_kernel
    kk = ck[3](ck[2](ck[1](F.conv2d(kernel, wk, ck[0].bias, padding=1))))
    return x * ka.conv_2(torch.cat([x, kk], dim=1)) + inp


def ufpnet(enc, tables, pads, inp):
    b, _, h, w = inp.shape
    k, dp = enc.kernel_size, pads["dp"]
    if KP == "triton":
        from . import kprior_triton as KT
        kc = enc.kernel_extra
        t = kc.Conv_tail
        y = code_head(kc, inp)
        logits = F.conv2d(t.mean[1](t.mean[0](y)), *pads["mean"], padding=1)
        varl = F.conv2d(t.var[1](t.var[0](y)), *pads["var"], padding=1)
        kern = torch.cat([KT.run(pads["tri"], logits[i:i + 1], varl[i:i + 1]) for i in range(b)])
    else:
        code = kernel_code(enc.kernel_extra, inp, pads)
        kern = F.pad(flow_sample(enc.flow, tables, code), (0, dp - k * k))  # [B*H*W, dp], zeros past k*k
    kernel = kern.view(b, h, w, dp).permute(0, 3, 1, 2)                     # channels_last view of [B, dp, H, W]
    kernel = kernel.half() if torch.is_autocast_enabled() else kernel.float()
    x = enc.intro(inp)
    feats = []
    for i, (e, down) in enumerate(zip(enc.encoders, enc.downs)):
        if len(e) == 1 and i <= 2:
            blk = e[0]
            x = naf(blk, x, kernel_att(blk.kernel_atttion, x, kernel, pads["katt"][i]))
            if i < 2:
                kernel = F.conv2d(kernel, *pads["down"][i], stride=2)
        else:
            for blk in e:
                x = naf(blk, x, x)
        feats.append(x)
        x = down(x)
    for blk in enc.middle_blks:
        x = naf(blk, x, x)
    return feats + [x]


# ------------------------------------------------------------------------------------------------ patches (tiled)
def blend_weights(g, size, overlap, device):
    """The per-patch weight maps that AdaRevD's _grids_inverse multiplies into the outputs, as one tensor [n, 1, k1, k2]."""
    _, _, h, w = g["size"]
    k1, k2 = min(h, size[0]), min(w, size[1])
    ones = torch.ones(len(g["idxes"]), 1, k1, k2, device=device)
    from .net import _grids_inverse
    g1 = dict(g, size=(1, 1, h, w))
    _grids_inverse(ones, g1, size, overlap)               # applies the ramps in place to `ones`
    return ones
