"""The dbisf path of Ghost-DeblurGAN (GhostDeblurGAN(fast=True)): the same network and state dict, written so that
torch.compile fuses it into fewer kernels and moves fewer bytes. Every change is exact algebra (up to the order of
floating-point sums):

  * depthwise convolutions (channel multiplier 1: the GhostModule cheap operations, conv_dw, the shortcut convs) as a
    sum of shifted slices in float32, so they fuse with the norm before and the norm statistics after them;
  * BatchNorm on the input statistics (the authors' train-mode inference) and the half-instance norm written out
    (var_mean in float32, one multiply-add), the squeeze-excite 1x1 convs on the pooled vector as products and sums;
    after a BatchNorm without ReLU (conv_dw of the stride-2 SE blocks) the pooled mean is exactly the BN shift (batch 1);
  * a 3x3 convolution (zero pad 1) of a nearest k-times upsampled map is k*k 3x3 convolutions of the map itself (each
    output phase sees at most 2x2 of its pixels): one convolution with k*k times the output channels and a pixel
    shuffle, so the upsampled maps (the 256-channel concatenation before `smooth`, the 1/2-scale sum before `smooth2`,
    the full-resolution 32-channel map before `final`) are never written;
  * a 3x3 convolution of a bias-free 1x1 lateral convolution is one 3x3 convolution with the product weights
    (lateral0-3 folded into smooth2 and td3-td1; lateral4 stays, its output is map4);
  * float16 copies of the dense conv weights made once (prepare), so under autocast no weight is cast in the forward.

prepare(net) computes the derived weights once (non-persistent buffers, from the loaded state dict).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------ derived weights
def phase_weight(w, k):
    """w [O, I, 3, 3] of a 3x3 conv (zero pad 1) applied to up_k(x) (nearest) -> [k*k*O, I, 3, 3] on x (zero pad 1)
    with shuffle(conv(x, w'), k) == conv(up_k(x), w). Phase-major channels (phase * O + o), so that the shuffle reads
    contiguous channels in channels-last memory."""
    o, i = w.shape[:2]
    out = w.new_zeros(k, k, o, i, 3, 3)
    for py in range(k):
        for px in range(k):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    oy, ox = (py + dy) // k, (px + dx) // k
                    out[py, px, :, :, oy + 1, ox + 1] += w[:, :, dy + 1, dx + 1]
    return out.reshape(k * k * o, i, 3, 3)


def shuffle(y, k):
    """[B, k*k*O, h, w] with phase-major channels -> [B, O, h*k, w*k] (pixel shuffle)."""
    b, c, h, w = y.shape
    o = c // (k * k)
    return y.view(b, k, k, o, h, w).permute(0, 3, 4, 1, 5, 2).reshape(b, o, h * k, w * k)


def lateral_weight(w, lat):
    """3x3 conv w [O, C, 3, 3] after a bias-free 1x1 conv lat [C, I, 1, 1] -> [O, I, 3, 3]."""
    return torch.einsum("ocyx,ci->oiyx", w, lat[:, :, 0, 0])


class Derived(nn.Module):
    """Holder of the derived weights (float32 and float16), non-persistent: not part of the state dict."""

    def put(self, name, v):
        v = v.float().contiguous()
        self.register_buffer(name, v, persistent=False)
        self.register_buffer(name + "_h", v.half(), persistent=False)


# inductor settings of the dbisf path (process-wide, set by prepare): 1x1 convs as matmuls (Triton templates that fuse
# the norm before them) and earlier realisation of values read several times (the shuffled phase sums are written once
# instead of being recomputed under every tap of the depthwise conv after them); 720p, max-autotune + CUDA graphs:
# 2.79 ms with neither, 2.61-2.69 with the first, 2.53-2.56 with both.
INDUCTOR = {"conv_1x1_as_mm": True, "realize_reads_threshold": 2}


@torch.no_grad()
def prepare(net):
    import torch._inductor.config as ic
    for k, v in INDUCTOR.items():
        setattr(ic, k, v)
    d = Derived()
    f = net.fpn
    for td, lat, key in ((f.td1, f.lateral3, "td1"), (f.td2, f.lateral2, "td2"), (f.td3, f.lateral1, "td3")):
        w = td[0].primary_conv[0].weight.float()
        d.put(key + "_up", phase_weight(w, 2))
        d.put(key + "_lat", lateral_weight(w, lat.weight.float()))
    w = net.smooth[0].primary_conv[0].weight.float()               # [64/2, 256, 3, 3] on cat(up8 h4, up4 h3, up2 h2, h1)
    c = w.shape[1] // 4
    for j, k in enumerate((8, 4, 2)):
        d.put(f"sm_up{k}", phase_weight(w[:, j * c:(j + 1) * c], k))
    d.put("sm_1", w[:, 3 * c:])
    w = net.smooth2[0].primary_conv[0].weight.float()              # on up2(s) + lateral0(enc0)
    d.put("sm2_up", phase_weight(w, 2))
    d.put("sm2_lat", lateral_weight(w, f.lateral0.weight.float()))
    pc = net.final.primary_conv[0]                                 # [2, 32, 3, 3] on up2(s)
    d.put("fin_up", phase_weight(pc.weight.float(), 2))
    d.put("fin_b", pc.bias.float().repeat(4))
    d = d.to(next(net.parameters()).device)
    object.__setattr__(net, "_derived", d)                         # not a submodule: not in modules() / state_dict
    for m in net.modules():                                        # float16 copies of the dense conv weights
        if isinstance(m, nn.Conv2d) and m.groups == 1:
            m.register_buffer("weight_h", m.weight.detach().half().contiguous(), persistent=False)
            if m.bias is not None:
                m.register_buffer("bias_h", m.bias.detach().half().contiguous(), persistent=False)


# ------------------------------------------------------------------------------------------------ building blocks
# phase / lateral folding per stage (False: as dbis, kept for measurements). 720p, max-autotune + CUDA graphs, with the
# INDUCTOR settings: all on 2.53 ms; smooth as dbis (concatenation of the upsampled heads) 2.56-2.57; also final as
# dbis 3.01, td as dbis 2.99 (both before the INDUCTOR settings, against 2.71-2.83).
FLAGS = {"td": True, "sm": True, "sm2": True, "fin": True}
ACT16 = True        # under autocast, activations that are written out are float16 (as in the authors' fp16 run)


def _a(t):
    return t.half() if ACT16 and torch.is_autocast_enabled("cuda") else t


def _p(owner, name):
    """owner.name, or its float16 copy owner.name_h under autocast."""
    if name is None:
        return None
    if torch.is_autocast_enabled("cuda"):
        return getattr(owner, name + "_h")
    return getattr(owner, name)


def conv(x, owner, w="weight", b=None, stride=1, pad=1):
    """A dense conv with the weight owner.w (bias owner.b); under autocast in float16 like the authors' conv."""
    w, b = _p(owner, w), _p(owner, b)
    return F.conv2d(x.to(w.dtype), w, b, stride, pad)


def convm(x, m, stride=None, pad=None):
    """nn.Conv2d m (groups 1) as conv()."""
    return conv(x, m, "weight", "bias" if m.bias is not None else None,
                m.stride if stride is None else stride, m.padding if pad is None else pad)


def dw(x, c, ch=None):
    """Depthwise conv c (groups = channels, multiplier 1) as a sum of shifted slices, float32. ch: only the first ch
    output channels."""
    w = c.weight if ch is None else c.weight[:ch]
    n = w.shape[0]
    x = x[:, :n].float()
    k, s, p = w.shape[-1], c.stride[0], c.padding[0]
    h, wd = x.shape[-2:]
    ho, wo = (h + 2 * p - k) // s + 1, (wd + 2 * p - k) // s + 1
    xp = F.pad(x, (p, p, p, p))
    acc = None
    for i in range(k):
        for j in range(k):
            t = xp[:, :, i:i + s * (ho - 1) + 1:s, j:j + s * (wo - 1) + 1:s] * w[:, 0, i, j].float().view(1, n, 1, 1)
            acc = t if acc is None else acc + t
    if c.bias is not None:
        acc = acc + c.bias[:n].float().view(1, n, 1, 1)
    return _a(acc)


def bn(y, m, relu=False):
    """BatchNorm2d m on the statistics of y (biased variance), float32."""
    y = y.float()
    var, mean = torch.var_mean(y, dim=(0, 2, 3), correction=0, keepdim=True)
    y = (y - mean) * (torch.rsqrt(var + m.eps) * m.weight.view(1, -1, 1, 1)) + m.bias.view(1, -1, 1, 1)
    return _a(F.relu(y) if relu else y)


def hin(x, h):
    """HINet: affine InstanceNorm on the first ceil(C/2) channels, float32."""
    ci = x.shape[1] - x.shape[1] // 2
    a = x[:, :ci].float()
    n = h.instance_norm
    var, mean = torch.var_mean(a, dim=(2, 3), correction=0, keepdim=True)
    a = (a - mean) * (torch.rsqrt(var + n.eps) * n.weight.view(1, -1, 1, 1)) + n.bias.view(1, -1, 1, 1)
    return _a(torch.cat([a, x[:, ci:].float()], dim=1))


def lin(s, c):
    """1x1 conv c on a pooled vector s [B, C] as products and sums (float32) -> [B, O]."""
    return (s[:, None, :] * c.weight[:, :, 0, 0].float()[None]).sum(-1) + c.bias.float()[None]


def ghost_bn(x, m):
    relu = isinstance(m.primary_conv[2], nn.ReLU)
    x1 = bn(convm(x, m.primary_conv[0]), m.primary_conv[1], relu)
    x2 = bn(dw(x1, m.cheap_operation[0]), m.cheap_operation[1], relu)
    return torch.cat([x1, x2], dim=1)[:, :m.oup]


def bottleneck(x, b):
    y = ghost_bn(x, b.ghost1)
    pooled = None
    if b.conv_dw is not None:
        y = bn(dw(y, b.conv_dw), b.bn_dw)
        if y.shape[0] == 1:                       # mean of a BatchNorm output over its own statistics = its shift
            pooled = b.bn_dw.bias.float()[None]
    if b.se is not None:
        s = y.mean((2, 3)) if pooled is None else pooled
        g = F.hardsigmoid(lin(F.relu(lin(s, b.se.conv_reduce)), b.se.conv_expand))
        y = _a(y.float() * g[:, :, None, None])
    if len(b.shortcut) == 0:
        sc = x.float()
    else:
        s0, s1, s2, s3 = b.shortcut
        sc = bn(convm(bn(dw(x, s0), s1), s2), s3)
    return _a(ghost_bn(y, b.ghost2).float() + sc)


def ghost_tail(x1, m):
    """GhostModule m (no norm) after its primary conv output x1: cat(x1, cheap(x1))[:, :oup], float32."""
    x1 = x1.float()
    return _a(torch.cat([x1, dw(x1, m.cheap_operation[0], m.oup - x1.shape[1]).float()], dim=1))


def head(x, h):
    """FPNHead: relu(ghost(relu(ghost(x))))."""
    y = F.relu(ghost_tail(convm(x, h.block0.primary_conv[0]), h.block0))
    return F.relu(ghost_tail(convm(y, h.block1.primary_conv[0]), h.block1))


def norm_relu_tail(x1, seq):
    """ghost_norm_relu (GhostModule -> HINet -> ReLU) after the primary conv output x1."""
    return F.relu(hin(ghost_tail(x1, seq[0]), seq[1]))


def up_conv(x, d, name, k, b=None):
    """conv(up_k(x), W) through the phase weights d.name = phase_weight(W, k)."""
    return shuffle(conv(x, d, name, b), k)


def bias(seq):
    return seq[0].primary_conv[0].bias.float().view(1, -1, 1, 1)


# ------------------------------------------------------------------------------------------------ the network
def forward(net, x):
    """net.forward of GhostDeblurGAN, fast. x [B, 3, H, W] in [0, 1]."""
    d = net._derived
    h, w = x.shape[-2:]
    x = x.float() * 2.0 - 1.0
    if h % net.mult or w % net.mult:
        x = F.pad(x, (0, -w % net.mult, 0, -h % net.mult), mode="replicate")
    f = net.fpn
    g = f.features
    enc0 = bn(convm(x, g.conv_stem), g.bn1, relu=True)
    t, enc = enc0, []
    for i in range(8):
        for b in getattr(g, f"blocks_{i}"):
            t = bottleneck(t, b)
        if i % 2 == 1:
            enc.append(t)
    enc1, enc2, enc3, enc4 = enc
    lateral4 = convm(enc4, f.lateral4)
    up = lambda t, k=2: F.interpolate(t, scale_factor=k, mode="nearest")  # noqa: E731
    pre = lambda seq, t: convm(t, seq[0].primary_conv[0])                 # noqa: E731
    if FLAGS["td"]:
        map3 = norm_relu_tail(conv(enc3, d, "td1_lat") + up_conv(lateral4, d, "td1_up", 2) + bias(f.td1), f.td1)
        map2 = norm_relu_tail(conv(enc2, d, "td2_lat") + up_conv(map3, d, "td2_up", 2) + bias(f.td2), f.td2)
        map1 = norm_relu_tail(conv(enc1, d, "td3_lat") + up_conv(map2, d, "td3_up", 2) + bias(f.td3), f.td3)
    else:
        map3 = norm_relu_tail(pre(f.td1, convm(enc3, f.lateral3).float() + up(lateral4.float())), f.td1)
        map2 = norm_relu_tail(pre(f.td2, convm(enc2, f.lateral2).float() + up(map3.float())), f.td2)
        map1 = norm_relu_tail(pre(f.td3, convm(enc1, f.lateral1).float() + up(map2.float())), f.td3)
    h4, h3, h2, h1 = head(lateral4, net.head4), head(map3, net.head3), head(map2, net.head2), head(map1, net.head1)
    if FLAGS["sm"]:
        s = (up_conv(h4, d, "sm_up8", 8) + up_conv(h3, d, "sm_up4", 4) + up_conv(h2, d, "sm_up2", 2)
             + conv(h1, d, "sm_1") + bias(net.smooth))
    else:
        s = pre(net.smooth, _a(torch.cat([up(h4, 8), up(h3, 4), up(h2, 2), h1], dim=1)))
    s = norm_relu_tail(s, net.smooth)
    if FLAGS["sm2"]:
        s = up_conv(s, d, "sm2_up", 2) + conv(enc0, d, "sm2_lat") + bias(net.smooth2)
    else:
        s = pre(net.smooth2, up(s.float()) + convm(enc0, f.lateral0).float())
    s = norm_relu_tail(s, net.smooth2)
    if FLAGS["fin"]:
        y = ghost_tail(up_conv(s, d, "fin_up", 2, "fin_b"), net.final)
    else:
        y = ghost_tail(pre([net.final], up(s)), net.final)
    y = torch.clamp(torch.tanh(y) + x, min=-1, max=1)
    return ((y + 1.0) / 2.0)[..., :h, :w]
