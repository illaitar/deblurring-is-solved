"""dbisf-IR-SDE: the fast path of IRSDE (net.py, fast=True). The same score U-Net and the same sampler, the same random
numbers, computed differently:

- the time embedding and every ResBlock's scale/shift MLP depend only on t: computed once for t = 0..T (tables);
- PreNorm's LayerNorm gain folded into the bias-free to_qkv 1x1 conv (exact up to rounding);
- convolutions in float16 (or bfloat16) on half copies of the weights, channels_last; LayerNorm (eps 1e-5, as the
  authors in float32), the linear attention's softmaxes and contractions, the time tables and the whole SDE update in
  float32 (the authors' code switches LayerNorm to eps 1e-3 under float16 and divides v by h*w in float16, which
  underflows: their fp16 autocast loses ~0.07 dB);
- the condition mu is reflect-padded once per image (pad(x - mu) = pad(x) - pad(mu));
- the 101 Gaussian draws of one image (seed 0, same order) generated once per image shape and reused (every image is
  sampled with the same seed, so they are the same tensors as the authors' draws);
- one reverse-SDE step (U-Net + drift + dispersion) is one function, compiled (torch.compile) once per shape.
"""
import math
import os

import torch
import torch.nn.functional as F

_DT = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
CTX_HALF = os.environ.get("DBISF_CTX", "half") == "half"   # the attention context GEMM in dt (fp32 accumulation)


def _ln32(x, g, eps=1e-5):
    x = x.float()
    var, mean = torch.var_mean(x, dim=1, unbiased=False, keepdim=True)
    return (x - mean) * (var + eps).rsqrt() * g


def setup(net, dtype="fp16", channels_last=True):
    """Half copies of the conv weights (plain attributes, not in the state dict), folded LayerNorm gains, the t tables.
    Idempotent; call after the weights are loaded and the net is on its device."""
    dt = _DT[dtype]
    dev = next(net.parameters()).device
    mf = torch.channels_last if channels_last else torch.contiguous_format
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, torch.nn.Conv2d):
                w = m.weight.detach()
                object.__setattr__(m, "_fw", w.to(dt).contiguous(memory_format=mf))
                object.__setattr__(m, "_fb", None if m.bias is None else m.bias.detach().to(dt))
        attns = [blk[2] for blk in net.downs] + [net.mid_attn] + [blk[2] for blk in net.ups]
        for a in attns:
            la, g = a.fn.fn, a.fn.norm.g.detach()
            w = la.to_qkv.weight.detach() * g.reshape(1, -1, 1, 1)
            object.__setattr__(la.to_qkv, "_fw", w.to(dt).contiguous(memory_format=mf))
        T = net.T
        t = torch.arange(T + 1, device=dev)
        temb = net.time_mlp(t)                                  # [T+1, 4 nf], float32
        for m in net.modules():
            if type(m).__name__ == "ResBlock":
                e = m.mlp(temb)
                s, b = e.chunk(2, dim=1)
                object.__setattr__(m, "_fs", (s + 1).contiguous())
                object.__setattr__(m, "_fsh", b.contiguous())
        sde = net.sde
        tab = {k: sde[k].to(dev) for k in ("thetas", "sigmas", "sigma_bars")}
        dtv = float(sde["dt"])
        object.__setattr__(net, "_ftab", {**tab, "dt": sde["dt"].to(dev), "sq": math.sqrt(dtv)})
        object.__setattr__(net, "_fidx", [torch.tensor([i], device=dev) for i in range(T + 1)])
    object.__setattr__(net, "_fdt", dt)
    object.__setattr__(net, "_fmf", mf)
    object.__setattr__(net, "_fready", True)


def _conv(m, x):
    return F.conv2d(x, m._fw, m._fb, m.stride, m.padding)


def _seq(m, x):
    """The up/down convs: Conv2d, or Upsample + Conv2d."""
    if isinstance(m, torch.nn.Conv2d):
        return _conv(m, x)
    return _conv(m[1], F.interpolate(x, scale_factor=2, mode="nearest"))


def _res(m, x, ti, dt):
    h = _conv(m.block1.proj, x)
    h = F.silu(h.float() * m._fs.index_select(0, ti)[:, :, None, None]
               + m._fsh.index_select(0, ti)[:, :, None, None]).to(dt)
    h = F.silu(_conv(m.block2.proj, h).float()).to(dt)
    r = x if isinstance(m.res_conv, torch.nn.Identity) else _conv(m.res_conv, x)
    return h + r


def _attn(a, x, dt, mf):
    """Linear attention in pixel-major layout (a free view of channels_last): softmaxes and the 32x32 context in
    float32; context and to_out's 1x1 conv merged into one [c, heads*d] matrix per image (exact algebra), applied to q
    as one matmul in dt; to_out's LayerNorm in float32 over the last dim. k's softmax over the pixels as exp(k - max)
    with the sum applied to the 32x32 context; the context's long contraction split in S chunks (a batched GEMM, not
    one CTA over a million pixels). One image (b = 1)."""
    la = a.fn.fn
    _, c, h, w = x.shape
    hw, H = h * w, la.heads
    n = _ln32(x, 1.0).to(dt)                                    # PreNorm gain folded into to_qkv
    qkv = _conv(la.to_qkv, n).permute(0, 2, 3, 1).reshape(hw, -1)
    hid = qkv.shape[1] // 3
    D = hid // H
    q = qkv[:, :hid].float().view(hw, H, D).softmax(dim=-1).view(hw, hid) * la.scale
    k = qkv[:, hid:2 * hid].float()
    e = (k - k.amax(dim=0)).exp()
    ssum = e.sum(dim=0)
    S = 64
    while hw % S:
        S //= 2
    if CTX_HALF and dt != torch.float32:      # e in (0, 1] and v (a conv output) in dt, accumulated in float32
        e16 = e.to(dt).view(S, hw // S, H, D).permute(0, 2, 3, 1).reshape(S * H, D, hw // S)
        v16 = qkv[:, 2 * hid:].view(S, hw // S, H, D).permute(0, 2, 1, 3).reshape(S * H, hw // S, D)
        ctx = torch.bmm(e16, v16, out_dtype=torch.float32).view(S, H, D, D).sum(dim=0)
    else:
        v = qkv[:, 2 * hid:].float()
        ctx = torch.matmul(e.view(S, hw // S, H, D).permute(0, 2, 3, 1),
                           v.view(S, hw // S, H, D).permute(0, 2, 1, 3)).sum(dim=0)      # [H, d, e]
    ctx = ctx / (ssum.view(H, D, 1) * hw)
    wo = la.to_out[0].weight.reshape(c, H, -1)                  # [c, H, e], float32
    m = torch.einsum("che,hde->chd", wo, ctx).reshape(c, hid)
    y = torch.mm(q.to(dt), m.t().to(dt)).float() + la.to_out[0].bias
    var, mean = torch.var_mean(y, dim=-1, unbiased=False, keepdim=True)
    y = (y - mean) * (var + 1e-5).rsqrt() * la.to_out[1].g.reshape(c)
    y = y.view(1, h, w, c).permute(0, 3, 1, 2)
    return (y + x.float()).to(dt).contiguous(memory_format=mf)


def unet(net, xp, mup, ti):
    """The score U-Net on reflect-padded state xp and condition mup (float32, [1, 3, Hp, Wp]); -> noise, float32."""
    dt, mf = net._fdt, net._fmf
    x = torch.cat([xp - mup, mup], dim=1).to(dt).contiguous(memory_format=mf)
    x = _conv(net.init_conv, x)
    x_ = x
    skips = []
    for b1, b2, attn, down in net.downs:
        x = _res(b1, x, ti, dt)
        skips.append(x)
        x = _attn(attn, _res(b2, x, ti, dt), dt, mf)
        skips.append(x)
        x = _seq(down, x)
    x = _res(net.mid_block2, _attn(net.mid_attn, _res(net.mid_block1, x, ti, dt), dt, mf), ti, dt)
    for b1, b2, attn, up in net.ups:
        x = _res(b1, torch.cat([x, skips.pop()], dim=1), ti, dt)
        x = _attn(attn, _res(b2, torch.cat([x, skips.pop()], dim=1), ti, dt), dt, mf)
        x = _seq(up, x)
    x = _res(net.final_res_block, torch.cat([x, x_], dim=1), ti, dt)
    return _conv(net.final_conv, x).float()


def step(net, x, mu, mup, z, ti):
    """One reverse-SDE step as sde_utils.IRSDE.reverse_sde_step (float32): x, mu [1, 3, H, W]; mup = pad(mu); z the
    step's N(0, 1) draw; ti the step's t as a [1] device tensor."""
    h, w = x.shape[2:]
    hp, wp = mup.shape[2:]
    xp = F.pad(x, (0, wp - w, 0, hp - h), "reflect")
    tab = net._ftab
    noise = unet(net, xp, mup, ti)[..., :h, :w].contiguous()
    score = -noise / tab["sigma_bars"].index_select(0, ti)
    sig = tab["sigmas"].index_select(0, ti)
    drift = (tab["thetas"].index_select(0, ti) * (mu - x) - sig ** 2 * score) * tab["dt"]
    return x - drift - sig * (z * tab["sq"])


def noises(net, mu):
    """The T + 1 draws of one image (start noise + one per step), seed net.seed in a forked RNG, cached per shape."""
    key = (tuple(mu.shape), mu.device, net.seed)
    c = getattr(net, "_fnoise", None)
    if c is not None and c[0] == key:
        return c[1]
    object.__setattr__(net, "_fnoise", None)
    devs = [mu.device.index if mu.device.index is not None else torch.cuda.current_device()] \
        if mu.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devs):
        torch.manual_seed(net.seed)
        zs = [torch.randn_like(mu) for _ in range(net.T + 1)]
    object.__setattr__(net, "_fnoise", (key, zs))
    return zs


def sample(net, mu, stepfn):
    zs = noises(net, mu)
    m = net.mult
    h, w = mu.shape[2:]
    mup = F.pad(mu, (0, -w % m, 0, -h % m), "reflect")
    x = mu + zs[0] * net.sde["max_sigma"]
    for k, t in enumerate(reversed(range(1, net.T + 1))):
        x = stepfn(x, mu, mup, zs[k + 1], net._fidx[t])
        if getattr(net, "_fgraphs", False):
            x = x.clone()
    return x
