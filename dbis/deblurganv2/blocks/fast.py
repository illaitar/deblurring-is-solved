"""dbisf DeblurGAN-v2: the same weights through a channels-last float16 (or float32) path built for torch.compile.

What it changes against the dbis forward (net.py), all exact in exact arithmetic:
  * the 1x1 convs that read the same input are one conv (Mixed_5b, Block35, Block17, Mixed_7a branch heads); their
    norms are per channel, so they normalise the merged output slice by slice as before;
  * Mixed_5b branch3: the 1x1 conv is applied before the 3x3 average pool (both linear, no bias), so it joins the merged
    1x1 conv and the pool runs on 64 channels instead of 192;
  * the residual scale of Block35 / Block17 is folded into their output 1x1 conv;
  * BatchNorm on running statistics (dbis-DeblurGANv2-MobileNet) is folded into the conv before it;
  * the bias of a conv followed by a norm on input statistics (td1..3, smooth, smooth2) is dropped (the mean removes it);
  * norms on input statistics are written as var_mean in float32 + one scale and shift, so that inductor fuses them with
    the activation, the residual add, the nearest upsampling and the concatenations;
  * fast_up: every 3x3 conv of a nearest-upsampled map (the head1..4 maps into smooth, the 2x upsampled smooth2 output
    into final) runs as phase convs (2x2 kernels) at the low resolution: up to 16x fewer MACs, and neither the
    512-channel concatenation at 1/4 nor the 64-channel map at full resolution is ever written;
  * weights cast once per precision into channels_last buffers (non-persistent: the state dict is the dbis one).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mobilenet import InvertedResidual


def _bn_affine(bn):
    return bn.weight.detach().float(), bn.bias.detach().float(), float(bn.eps)


class FastWeights(nn.Module):
    """Prepared tensors of one precision: buffers <key>_w, <key>_b, <key>_g, <key>_s; static facts in self.meta."""

    def __init__(self, net, dtype):
        super().__init__()
        self.dtype = dtype
        self.mf = torch.channels_last if net.fast_cl else torch.contiguous_format
        self.meta = {}
        bs = net.fpn_batch_stats
        fpn = net.fpn
        if fpn.backbone == "inception":
            self._basic("enc0", fpn.enc0, bs)
            self._basic("enc1_0", fpn.enc1[0], bs)
            self._basic("enc1_1", fpn.enc1[1], bs)
            self._basic("enc2_0", fpn.enc2[0], bs)
            self._basic("enc2_1", fpn.enc2[1], bs)
            m5b = fpn.enc3[0]
            self._merged("m5b_h", [m5b.branch0, m5b.branch1[0], m5b.branch2[0], m5b.branch3[1]], bs)
            self._basic("m5b_b1", m5b.branch1[1], bs)
            self._basic("m5b_b2a", m5b.branch2[1], bs)
            self._basic("m5b_b2b", m5b.branch2[2], bs)
            for i, b in enumerate(fpn.enc3[1]):
                p = f"b35_{i}"
                self._merged(p + "_h", [b.branch0, b.branch1[0], b.branch2[0]], bs)
                self._basic(p + "_b1", b.branch1[1], bs)
                self._basic(p + "_b2a", b.branch2[1], bs)
                self._basic(p + "_b2b", b.branch2[2], bs)
                self._conv(p + "_proj", b.conv2d, scale=b.scale)
            m6a = fpn.enc3[2]
            self._basic("m6a_b0", m6a.branch0, bs)
            self._basic("m6a_b1a", m6a.branch1[0], bs)
            self._basic("m6a_b1b", m6a.branch1[1], bs)
            self._basic("m6a_b1c", m6a.branch1[2], bs)
            for i, b in enumerate(fpn.enc4[0]):
                p = f"b17_{i}"
                self._merged(p + "_h", [b.branch0, b.branch1[0]], bs)
                self._basic(p + "_b1a", b.branch1[1], bs)
                self._basic(p + "_b1b", b.branch1[2], bs)
                self._conv(p + "_proj", b.conv2d, scale=b.scale)
            m7a = fpn.enc4[1]
            self._merged("m7a_h", [m7a.branch0[0], m7a.branch1[0], m7a.branch2[0]], bs)
            self._basic("m7a_b0", m7a.branch0[1], bs)
            self._basic("m7a_b1", m7a.branch1[1], bs)
            self._basic("m7a_b2a", m7a.branch2[1], bs)
            self._basic("m7a_b2b", m7a.branch2[2], bs)
        else:
            feats = list(fpn.enc0) + list(fpn.enc1) + list(fpn.enc2) + list(fpn.enc3) + list(fpn.enc4)
            self.mb = []
            for i, f in enumerate(feats):
                if isinstance(f, InvertedResidual):
                    mods, ops = list(f.conv), []
                    for j in range(0, len(mods), 3):
                        conv, bn = mods[j], mods[j + 1]
                        act = j + 2 < len(mods) and isinstance(mods[j + 2], nn.ReLU6)
                        k = f"mb{i}_{j // 3}"
                        self._conv_bn(k, conv, bn, bs)
                        ops.append((k, "relu6" if act else None))
                    self.mb.append((ops, f.use_res_connect))
                else:                                   # stem conv_bn: Sequential(conv, BN, ReLU6)
                    k = f"mb{i}_0"
                    self._conv_bn(k, f[0], f[1], bs)
                    self.mb.append(([(k, "relu6")], False))
        for n in ("lateral0", "lateral1", "lateral2", "lateral3", "lateral4"):
            self._conv(n, getattr(fpn, n))
        for n in ("td1", "td2", "td3"):
            self._conv(n, getattr(fpn, n)[0], norm="in", drop_bias=True)
        for n in ("head1", "head2", "head3", "head4"):
            h = getattr(net, n)
            self._conv(n + "_0", h.block0)
            self._conv(n + "_1", h.block1)
        self.up = net.fast_up
        if self.up:        # 3x3 convs of nearest-upsampled maps as phase convs at the low resolution (see conv_up)
            sm, nf = net.smooth[0], net.smooth[0].out_channels
            w = sm.weight.detach().float()
            self._put("smooth", w[:, 3 * nf:], None, sm, norm="in")              # head1 part (1/4 already)
            self._up("smooth_2", w[:, 2 * nf:3 * nf], 2)
            self._up("smooth_3", w[:, nf:2 * nf], 4)
            self._up("smooth_4", w[:, :nf], 8)
            self._up("final", net.final.weight.detach().float(), 2)
            self.register_buffer("final_bias", net.final.bias.detach().float().view(1, -1, 1, 1), persistent=False)
        else:
            self._conv("smooth", net.smooth[0], norm="in", drop_bias=True)
            self._conv("final", net.final)
        self._conv("smooth2", net.smooth2[0], norm="in", drop_bias=True)

    # ---------------------------------------------------------------- building
    def _put(self, key, w, b, conv, norm=None, g=None, s=None, eps=1e-5):
        self.register_buffer(key + "_w", w.to(self.dtype).contiguous(memory_format=self.mf),
                             persistent=False)
        if b is not None:
            self.register_buffer(key + "_b", b.to(self.dtype).contiguous(), persistent=False)
        if g is not None:
            self.register_buffer(key + "_g", g.float().view(1, -1, 1, 1).contiguous(), persistent=False)
            self.register_buffer(key + "_s", s.float().view(1, -1, 1, 1).contiguous(), persistent=False)
        self.meta[key] = dict(stride=conv.stride, padding=conv.padding, groups=conv.groups, bias=b is not None,
                              norm=norm, affine=g is not None, eps=eps)

    def _up(self, key, w, s):
        """conv3x3(pad 1) of a map upsampled s times (nearest) = per output phase a 2x2 conv of the low-res map. Row
        phases: top (first row of an s-block: low rows I-1, I), mid (inner rows: row I only), bot (last row: I, I+1);
        the same for columns. All phases stacked into one 2x2 conv with padding 1 (output (h+1, w+1); top and mid read
        output row I, bot row I + 1)."""
        ph = ["top", "bot"] if s == 2 else ["top", "mid", "bot"]

        def rows(k, p, d):              # k [..., 3 (dim d) ...] -> the 2-tap kernel of phase p along d
            a, b, c = k.unbind(d)
            t = {"top": (a, b + c), "mid": (torch.zeros_like(a), a + b + c), "bot": (a + b, c)}[p]
            return torch.stack(t, d)
        ks = [rows(rows(w, rp, 2), cp, 3) for rp in ph for cp in ph]
        self.register_buffer(key + "_w", torch.cat(ks).to(self.dtype).contiguous(memory_format=self.mf),
                             persistent=False)
        self.meta[key] = dict(s=s, n=len(ph), co=w.shape[0])

    def _conv(self, key, conv, scale=None, norm=None, drop_bias=False):
        w = conv.weight.detach().float()
        b = None if conv.bias is None or drop_bias else conv.bias.detach().float()
        if scale is not None:
            w, b = w * scale, (b * scale if b is not None else None)
        self._put(key, w, b, conv, norm=norm, eps=1e-5)

    def _conv_bn(self, key, conv, bn, bs):
        w = conv.weight.detach().float()
        g, s, eps = _bn_affine(bn)
        if bs:
            self._put(key, w, None, conv, norm="bn", g=g, s=s, eps=eps)
        else:                                           # running statistics: one scale and shift
            k = g / torch.sqrt(bn.running_var.detach().float() + eps)
            sh = s - bn.running_mean.detach().float() * k
            if self.dtype == torch.float32:             # folded into the conv
                self._put(key, w * k.view(-1, 1, 1, 1), sh, conv)
            else:                                       # float16: applied in float32 after the conv (fused epilogue),
                self._put(key, w, None, conv, norm="affine", g=k, s=sh)   # the folded fp16 weights cost 0.03 dB

    def _basic(self, key, m, bs):
        self._conv_bn(key, m.conv, m.bn, bs)

    def _merged(self, key, ms, bs):
        """1x1 BasicConv2d's on one input as one conv; the norm affine concatenated (batch stats are per channel)."""
        assert all(m.conv.kernel_size == (1, 1) and m.conv.stride == (1, 1) for m in ms) and bs
        w = torch.cat([m.conv.weight.detach().float() for m in ms])
        g = torch.cat([m.bn.weight.detach().float() for m in ms])
        s = torch.cat([m.bn.bias.detach().float() for m in ms])
        eps = {float(m.bn.eps) for m in ms}
        assert len(eps) == 1
        self._put(key, w, None, ms[0].conv, norm="bn_raw", g=g, s=s, eps=eps.pop())
        self.meta[key]["split"] = [m.conv.out_channels for m in ms]


# -------------------------------------------------------------------- the forward pieces
def _stats_norm(y, fw, key, act):
    """norm on the statistics of y (BatchNorm in train mode with batch 1 / InstanceNorm) in float32, then act."""
    m = fw.meta[key]
    yf = y.float()
    var, mean = torch.var_mean(yf, dim=(0, 2, 3) if m["norm"] != "in" else (2, 3), keepdim=True, correction=0)
    r = torch.rsqrt(var + m["eps"])
    if m["affine"]:
        sc = getattr(fw, key + "_g") * r
        sh = getattr(fw, key + "_s") - mean * sc
    else:
        sc, sh = r, -mean * r
    return _act(yf * sc + sh, act).to(fw.dtype)


def _act(y, act):
    if act == "relu":
        return F.relu(y)
    if act == "relu6":
        return y.clamp(0.0, 6.0)
    return y


def conv(fw, key, x, act=None, norm=True):
    m = fw.meta[key]
    y = F.conv2d(x, getattr(fw, key + "_w"), getattr(fw, key + "_b") if m["bias"] else None, m["stride"], m["padding"],
                 1, m["groups"])
    if m["norm"] == "affine":
        return _act(y.float() * getattr(fw, key + "_g") + getattr(fw, key + "_s"), act).to(fw.dtype)
    if m["norm"] and norm:
        return _stats_norm(y, fw, key, act)
    return _act(y, act)


def _slice_norm(y, fw, key, lo, hi, act="relu"):
    """the norm of channels lo:hi of a merged 1x1 conv output y."""
    m = fw.meta[key]
    yf = y[:, lo:hi].float()
    var, mean = torch.var_mean(yf, dim=(0, 2, 3), keepdim=True, correction=0)
    sc = getattr(fw, key + "_g")[:, lo:hi] * torch.rsqrt(var + m["eps"])
    sh = getattr(fw, key + "_s")[:, lo:hi] - mean * sc
    return _act(yf * sc + sh, act).to(fw.dtype)


def _mixed_5b(fw, x):
    y = conv(fw, "m5b_h", x, norm=False)
    b0 = _slice_norm(y, fw, "m5b_h", 0, 96)
    b1 = conv(fw, "m5b_b1", _slice_norm(y, fw, "m5b_h", 96, 144), "relu")
    b2 = conv(fw, "m5b_b2b", conv(fw, "m5b_b2a", _slice_norm(y, fw, "m5b_h", 144, 208), "relu"), "relu")
    b3 = F.avg_pool2d(y[:, 208:272], 3, 1, 1, count_include_pad=False)        # conv first, pool after (both linear)
    return torch.cat([b0, b1, b2, _pool_norm(b3, fw)], 1)


def _pool_norm(b3, fw):
    m = fw.meta["m5b_h"]
    yf = b3.float()
    var, mean = torch.var_mean(yf, dim=(0, 2, 3), keepdim=True, correction=0)
    sc = getattr(fw, "m5b_h_g")[:, 208:272] * torch.rsqrt(var + m["eps"])
    sh = getattr(fw, "m5b_h_s")[:, 208:272] - mean * sc
    return F.relu(yf * sc + sh).to(fw.dtype)


def _block35(fw, i, x):
    p = f"b35_{i}"
    y = conv(fw, p + "_h", x, norm=False)
    b0 = _slice_norm(y, fw, p + "_h", 0, 32)
    b1 = conv(fw, p + "_b1", _slice_norm(y, fw, p + "_h", 32, 64), "relu")
    b2 = conv(fw, p + "_b2b", conv(fw, p + "_b2a", _slice_norm(y, fw, p + "_h", 64, 96), "relu"), "relu")
    out = conv(fw, p + "_proj", torch.cat([b0, b1, b2], 1))
    return F.relu(out + x)


def _mixed_6a(fw, x):
    b0 = conv(fw, "m6a_b0", x, "relu")
    b1 = conv(fw, "m6a_b1c", conv(fw, "m6a_b1b", conv(fw, "m6a_b1a", x, "relu"), "relu"), "relu")
    return torch.cat([b0, b1, F.max_pool2d(x, 3, 2)], 1)


def _block17(fw, i, x):
    p = f"b17_{i}"
    y = conv(fw, p + "_h", x, norm=False)
    b0 = _slice_norm(y, fw, p + "_h", 0, 192)
    b1 = conv(fw, p + "_b1b", conv(fw, p + "_b1a", _slice_norm(y, fw, p + "_h", 192, 320), "relu"), "relu")
    out = conv(fw, p + "_proj", torch.cat([b0, b1], 1))
    return F.relu(out + x)


def _mixed_7a(fw, x):
    y = conv(fw, "m7a_h", x, norm=False)
    b0 = conv(fw, "m7a_b0", _slice_norm(y, fw, "m7a_h", 0, 256), "relu")
    b1 = conv(fw, "m7a_b1", _slice_norm(y, fw, "m7a_h", 256, 512), "relu")
    b2 = conv(fw, "m7a_b2b", conv(fw, "m7a_b2a", _slice_norm(y, fw, "m7a_h", 512, 768), "relu"), "relu")
    return torch.cat([b0, b1, b2, F.max_pool2d(x, 3, 2)], 1)


def _up(x, s):
    return F.interpolate(x, scale_factor=s, mode="nearest")


def _phase_index(n, s, dev):
    y = torch.arange(n, device=dev)
    p = y % s
    k = p if s == 2 else torch.where(p == 0, 0, torch.where(p == s - 1, 2, 1))
    return k, y // s + (p == s - 1).long()


def conv_up(fw, key, x):
    """conv3x3(up_s(x)) (zero padding 1, no bias) for nearest upsampling by s, from the phase convs of FastWeights._up."""
    m = fw.meta[key]
    s, n, co = m["s"], m["n"], m["co"]
    p = F.conv2d(x, getattr(fw, key + "_w"), None, 1, 1)                    # [B, n*n*co, h+1, w+1]
    b, _, h1, w1 = p.shape
    q = p.view(b, n, n, co, h1, w1).permute(0, 4, 5, 1, 2, 3)                # [B, h+1, w+1, n, n, co]
    rk, ri = _phase_index((h1 - 1) * s, s, x.device)
    ck, ci = _phase_index((w1 - 1) * s, s, x.device)
    out = q[:, ri[:, None], ci[None, :], rk[:, None], ck[None, :]]          # [B, H, W, co]
    return out.permute(0, 3, 1, 2)


def fpn_inception(fw, x):
    e0 = conv(fw, "enc0", x, "relu")
    e1 = F.max_pool2d(conv(fw, "enc1_1", conv(fw, "enc1_0", e0, "relu"), "relu"), 3, 2)
    e2 = F.max_pool2d(conv(fw, "enc2_1", conv(fw, "enc2_0", e1, "relu"), "relu"), 3, 2)
    e3 = _mixed_5b(fw, e2)
    for i in range(10):
        e3 = _block35(fw, i, e3)
    e3 = _mixed_6a(fw, e3)
    e4 = e3
    for i in range(20):
        e4 = _block17(fw, i, e4)
    e4 = _mixed_7a(fw, e4)
    p = lambda t, s: F.pad(t, s, "reflect")  # noqa: E731
    l4, l3, l2 = p(conv(fw, "lateral4", e4), (1,) * 4), p(conv(fw, "lateral3", e3), (1,) * 4), conv(fw, "lateral2", e2)
    l1, l0 = p(conv(fw, "lateral1", e1), (1,) * 4), conv(fw, "lateral0", e0)
    m3 = conv(fw, "td1", l3 + _up(l4, 2), "relu")
    m2 = conv(fw, "td2", p(l2, (1, 2, 1, 2)) + _up(m3, 2), "relu")
    m1 = conv(fw, "td3", l1 + _up(m2, 2), "relu")
    return p(l0, (0, 1, 0, 1)), m1, m2, m3, l4


def fpn_mobilenet(fw, x):
    es, h = [], x
    for ops, res in fw.mb:
        y = h
        for k, act in ops:
            y = conv(fw, k, y, act)
        h = h + y if res else y
        es.append(h)
    e0, e1, e2, e3, e4 = es[1], es[3], es[6], es[10], es[15]
    l4 = conv(fw, "lateral4", e4)
    m3 = conv(fw, "td1", conv(fw, "lateral3", e3) + _up(l4, 2), "relu")
    m2 = conv(fw, "td2", conv(fw, "lateral2", e2) + _up(m3, 2), "relu")
    m1 = conv(fw, "td3", conv(fw, "lateral1", e1) + _up(m2, 2), "relu")
    return conv(fw, "lateral0", e0), m1, m2, m3, l4


def head(fw, n, x):
    return conv(fw, n + "_1", conv(fw, n + "_0", x, "relu"), "relu")


def forward(net, fw, x):
    """x: [B, 3, H, W] in [-1, 1], float32, H and W multiples of 32 -> y in [-1, 1] (float32), as net.forward."""
    xi = x.to(fw.dtype).contiguous(memory_format=fw.mf)
    fpn = fpn_inception if net.fpn.backbone == "inception" else fpn_mobilenet
    m0, m1, m2, m3, m4 = fpn(fw, xi)
    h4, h3, h2, h1 = head(fw, "head4", m4), head(fw, "head3", m3), head(fw, "head2", m2), head(fw, "head1", m1)
    if not fw.up:
        s = _up(conv(fw, "smooth", torch.cat([_up(h4, 8), _up(h3, 4), _up(h2, 2), h1], 1), "relu"), 2)
        s = _up(conv(fw, "smooth2", s + m0, "relu"), 2)
        return torch.clamp(torch.tanh(conv(fw, "final", s).float()) + x, -1, 1)
    y = (conv(fw, "smooth", h1, norm=False).float() + conv_up(fw, "smooth_2", h2).float()
         + conv_up(fw, "smooth_3", h3).float() + conv_up(fw, "smooth_4", h4).float())
    s = _up(_stats_norm(y, fw, "smooth", "relu"), 2)
    s = conv(fw, "smooth2", s + m0, "relu")
    return torch.clamp(torch.tanh(conv_up(fw, "final", s).float() + fw.final_bias) + x, -1, 1)
