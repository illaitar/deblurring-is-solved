"""dbisf: the fast inference paths of CDVDTSP and CDVDTSPNL (net.py, fast=True). The same networks and weights; the
maths of the dbis path, rearranged:

CDVD-TSP
  * stage-1 reconstructions shared between windows: r_t = recons(t-1, t, t+1) is the same in every window that holds
    it, so each is computed once (1 stage-1 and 1 stage-2 pass per output frame instead of 3 + 1);
  * PWC-Net's feature pyramid of each frame computed once (every frame is the first or second image of 2 to 4 flows);
  * the cost volume in plain float32 sums (no float64 emulation of the CuPy kernel's rounding);
  * the 5x5 mean filter as one depthwise conv, the warp's validity mask from one channel (the same values);
  * the U-Net in channels_last; torch.compile of the two pieces (frame features, one cascade step).
CDVD-TSPNL
  * (1, k, k) Conv3d layers as Conv2d over the frames, the (3, 3, 3) Conv3d / (3, 4, 4) ConvTranspose3d as one 2-D
    conv over the three time-shifted frames stacked on channels, the 1x1x1 fusion as a 1x1 conv;
  * the 8x8 patch unfold / fold of the attention as reshapes (non-overlapping patches), softmax written in float16
    (autocast: the float32 softmax was cast to float16 for the next product anyway);
  * the 5x5 mean filter of the sharpness prior as one depthwise conv, all frames at once;
  * stepper (the benchmark's sliding window, oldest frame emitted): SpyNet flows of the input pairs and the stage-1
    extractor features of every frame computed once; in stage 2 only what the emitted frame needs (its forward
    propagation step, its prior, its SRN pass; no forward flows).
"""
import math

import torch
import torch.nn.functional as F


# ===================================================================================================== CDVD-TSP
def _ceil64(v):
    return int(math.floor(math.ceil(v / 64.0) * 64.0))


def tsp_feats(net, img):
    """PWC-Net's pyramid of one image (FlowPWC.estimate_flow: resized to a multiple of 64 first)."""
    h, w = img.shape[-2:]
    x = F.interpolate(input=img, size=(_ceil64(h), _ceil64(w)), mode="bilinear", align_corners=False)
    return tuple(net.flow_net.moduleNetwork.moduleExtractor(x))


_LEVELS = ((6, "moduleSix"), (5, "moduleFiv"), (4, "moduleFou"), (3, "moduleThr"), (2, "moduleTwo"))
_CONVS = ("moduleOne", "moduleTwo", "moduleThr", "moduleFou", "moduleFiv", "moduleSix")


def tsp_setup(net):
    """Once, after the weights are loaded: PWC-Net decoder weights with zero input channels appended so that every
    decoder input has a multiple of 8 channels (81 + 32 + 2 + 2 = 117 -> 120, ...; tensor-core convs). The zero
    channels meet zero weights: the same sums. net._pwc = {level: (pad, [(w, b) x 6], upfeat weight)}."""
    N = net.flow_net.moduleNetwork
    pads = {L: (-getattr(N, n).moduleOne[0].in_channels) % 8 for L, n in _LEVELS}
    pwc = {}
    for L, n in _LEVELS:
        dec, p = getattr(N, n), pads[L]
        convs = []
        for cn in _CONVS:
            cv = getattr(dec, cn)[0]
            w = cv.weight.detach()
            convs.append((torch.cat([w, w.new_zeros(w.shape[0], p, *w.shape[2:])], 1), cv.bias.detach()))
        up = None
        if L < 6:
            u = dec.moduleUpfeat.weight.detach()                        # (in, out, 4, 4): in = level L+1 feature
            up = torch.cat([u, u.new_zeros(pads[L + 1], *u.shape[1:])], 0)
        pwc[L] = (p, convs, up)
    r = N.moduleRefiner.moduleMain[0].weight.detach()
    pwc["refiner"] = torch.cat([r, r.new_zeros(r.shape[0], pads[2], *r.shape[2:])], 1)
    object.__setattr__(net, "_pwc", pwc)


def corr_fast(first, second):
    """The cost volume (blocks/correlation.py, exact=False: float32 sums over the channels) from a strided view of
    the padded second map instead of 81 stacked copies."""
    first, second = first.float(), second.float()
    b, c, h, w = first.shape
    p2 = F.pad(second, (4, 4, 4, 4))
    s = p2.stride()
    win = p2.as_strided((b, c, 9, 9, h, w), (s[0], s[1], s[2], s[3], s[2], s[3]))
    return (first[:, :, None, None] * win).sum(1).reshape(b, 81, h, w) / c


def _decode(net, L, first, second, prev):
    """Decoder(L).forward with the padded weights of tsp_setup. Its dense features are kept in the dtype of the
    pyramid (float16 under autocast): every consumer is a conv that autocast feeds float16 anyway."""
    from .blocks.pwcnet import backward_warp
    dec = getattr(net.flow_net.moduleNetwork, dict(_LEVELS)[L])
    p, convs, up = net._pwc[L]
    if prev is None:
        parts = [F.leaky_relu(corr_fast(first, second), negative_slope=0.1).to(first.dtype)]
    else:
        flow = dec.moduleUpflow(prev["tensorFlow"])
        feat = F.conv_transpose2d(prev["tensorFeat"], up, dec.moduleUpfeat.bias, stride=2, padding=1)
        vol = F.leaky_relu(corr_fast(first, backward_warp(second, flow * dec.dblBackward)), negative_slope=0.1)
        parts = [vol.to(first.dtype), first, flow.to(first.dtype), feat.to(first.dtype)]
    if p:
        parts.append(first.new_zeros((first.shape[0], p) + first.shape[2:]))
    feat = torch.cat(parts, 1)
    for w, b in convs[:5]:
        feat = torch.cat([F.leaky_relu(F.conv2d(feat, w, b, padding=1), negative_slope=0.1), feat], 1)
    w, b = convs[5]
    return {"tensorFlow": F.conv2d(feat, w, b, padding=1), "tensorFeat": feat}


def tsp_flow(net, fa, fb, h, w):
    """Flow from the pyramids of first (fa) and second (fb) -> pixels at (h, w), as FlowPWC.estimate_flow."""
    N = net.flow_net.moduleNetwork
    est = None
    for k, (L, _) in enumerate(_LEVELS):
        est = _decode(net, L, fa[-1 - k], fb[-1 - k], est)
    rm = N.moduleRefiner.moduleMain
    x = F.leaky_relu(F.conv2d(est["tensorFeat"], net._pwc["refiner"], rm[0].bias, padding=1), negative_slope=0.1)
    fl = est["tensorFlow"] + rm[2:](x)
    ph, pw = fa[0].shape[-2] * 2, fa[0].shape[-1] * 2
    flow = 20.0 * F.interpolate(input=fl, size=(h, w), mode="bilinear", align_corners=False)
    return torch.cat([flow[:, 0:1] * (float(w) / float(pw)), flow[:, 1:2] * (float(h) / float(ph))], 1)


def tsp_warp(x, flo):
    """FlowPWC.warp: x sampled with the flow (border), times the validity mask (one channel, broadcast)."""
    B, _, H, W = x.size()
    xx = torch.arange(0, W, device=x.device).view(1, 1, 1, W).expand(B, 1, H, W)
    yy = torch.arange(0, H, device=x.device).view(1, 1, H, 1).expand(B, 1, H, W)
    vgrid = torch.cat((xx, yy), 1).float() + flo
    vgrid = torch.stack([2.0 * vgrid[:, 0] / max(W - 1, 1) - 1.0, 2.0 * vgrid[:, 1] / max(H - 1, 1) - 1.0], 3)
    output = F.grid_sample(x, vgrid, padding_mode="border", align_corners=True)
    mask = F.grid_sample(torch.ones((B, 1, H, W), device=x.device), vgrid, align_corners=True)
    mask = (mask >= 0.999).to(mask.dtype)
    return output * mask, mask


def mean5(img):
    """utils.calc_meanFilter (5x5 box, zero padding, per channel) as one depthwise conv, in img's dtype."""
    c = img.shape[1]
    mf = torch.full((c, 1, 5, 5), 1.0 / 25, device=img.device, dtype=torch.float32).type_as(img)
    return F.conv2d(img, mf, bias=None, stride=1, padding=2, groups=c).to(img.dtype)


def tsp_step(net, prev, cur, nxt, fp, fc, fn):
    """One cascade step: recons_net(stage_input(prev, cur, nxt)) from the frames and their PWC pyramids."""
    h, w = cur.shape[-2:]
    w0, m0 = tsp_warp(prev, tsp_flow(net, fc, fp, h, w))
    w2, m2 = tsp_warp(nxt, tsp_flow(net, fc, fn, h, w))
    mid = mean5(cur)
    diff = torch.zeros_like(mid)
    for im in (mean5(w0), mid, mean5(w2)):
        diff = diff + (im - mid).pow(2)
    diff = diff / (2 * 1.0 * 1.0)
    luck = torch.exp(-torch.sqrt(torch.sum(diff, dim=1, keepdim=True)))
    luck = luck * (m0 * m2 > 0).float()
    inp = torch.cat([w0, cur, w2, luck], dim=1).contiguous(memory_format=torch.channels_last)
    return net.recons_net(inp)


class TSPStream:
    """Frames in, one restored frame out per frame once the 5-frame window is full. Keeps the last 3 frames with their
    pyramids and the last 3 stage-1 reconstructions with theirs. feat(img) and step(...) may be compiled."""

    def __init__(self, net, feat, step):
        self.net, self.feat, self.stepf = net, feat, step
        self.xs, self.rs = [], []

    def push(self, x):
        self.xs = (self.xs + [(x, self.feat(x))])[-3:]
        if len(self.xs) < 3:
            return None
        (a, fa), (b, fb), (c, fc) = self.xs
        r = self.stepf(a, b, c, fa, fb, fc)
        self.rs = (self.rs + [(r, self.feat(r))])[-3:]
        if len(self.rs) < 3:
            return None
        (a, fa), (b, fb), (c, fc) = self.rs
        return self.stepf(a, b, c, fa, fb, fc)


# ===================================================================================================== CDVD-TSPNL
CL = torch.channels_last


def nl_setup(net, channels_last=True):
    """Once, after the weights are loaded: the 2-D forms of the 3-D conv weights (net._w2d), and with channels_last
    every 2-D conv weight in that layout (the inputs of a stage are made channels_last too)."""
    mf = CL if channels_last else torch.contiguous_format
    e = net.extractor_2dres
    w = {"ext": e.conv.weight[:, :, 0], "fusion": net.fusion.weight[:, :, 0]}
    for j, blk in enumerate(e.main[0]):
        w[f"ext{j}.1"], w[f"ext{j}.2"] = blk.conv1.weight[:, :, 0], blk.conv2.weight[:, :, 0]
    cd, cu = net.conv_downsample, net.conv_upsample
    w["down"] = cd.weight.permute(0, 2, 1, 3, 4).flatten(1, 2)                     # (c, 3c, 3, 3): [k=0 | k=1 | k=2]
    w["up"] = torch.cat([cu.weight[:, :, 0], cu.weight[:, :, 1], cu.weight[:, :, 2]], 0)   # (3c, c, 4, 4)
    for m in net.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            m.to(memory_format=mf)
    w = {k: v.detach().contiguous(memory_format=mf) for k, v in w.items()}
    object.__setattr__(net, "_w2d", w)
    object.__setattr__(net, "_cl", channels_last)


def _fmt(net, x):
    return x.contiguous(memory_format=CL) if getattr(net, "_cl", False) else x


def _w(net, name, default):
    d = getattr(net, "_w2d", None)
    return d[name] if d is not None else default


def nl_extract(net, x):
    """extractor_2dres on frames (t, 3, h, w) -> (t, c, h, w)."""
    e = net.extractor_2dres
    y = F.conv2d(_fmt(net, x), _w(net, "ext", e.conv.weight[:, :, 0]), e.conv.bias, padding=1)
    for j, blk in enumerate(e.main[0]):
        h = F.relu(F.conv2d(y, _w(net, f"ext{j}.1", blk.conv1.weight[:, :, 0]), blk.conv1.bias, padding=1))
        y = y + F.conv2d(h, _w(net, f"ext{j}.2", blk.conv2.weight[:, :, 0]), blk.conv2.bias, padding=1)
    return y


def _tshift(x):
    """(t, c, h, w) -> (t, 3c, h, w): [x[t-1], x[t], x[t+1]] on channels, zeros outside the clip."""
    z = x.new_zeros((1,) + x.shape[1:])
    return torch.cat([torch.cat([z, x[:-1]]), x, torch.cat([x[1:], z])], 1)


def nl_down(net, f):
    """conv_downsample (Conv3d 3x3x3, stride (1, 2, 2)) on (t, c, h, w) as one Conv2d over shifted frames."""
    cv = net.conv_downsample
    w = _w(net, "down", None)
    if w is None:
        w = cv.weight.permute(0, 2, 1, 3, 4).flatten(1, 2)             # (c, 3c, 3, 3): [k=0 | k=1 | k=2]
    return F.conv2d(_fmt(net, _tshift(f)), w, cv.bias, stride=2, padding=1)


def nl_up(net, a):
    """conv_upsample (ConvTranspose3d (3, 4, 4), stride (1, 2, 2), padding 1): out[t] = sum_k convT(a[t+1-k], W_k),
    as one ConvTranspose2d over [a[t+1], a[t], a[t-1]] on channels."""
    cv = net.conv_upsample
    w = _w(net, "up", None)
    if w is None:
        w = torch.cat([cv.weight[:, :, 0], cv.weight[:, :, 1], cv.weight[:, :, 2]], 0)   # (3c, c, 4, 4)
    z = a.new_zeros((1,) + a.shape[1:])
    x = torch.cat([torch.cat([a[1:], z]), a, torch.cat([z, a[:-1]])], 1)
    return F.conv_transpose2d(_fmt(net, x), w, cv.bias, stride=2, padding=1)


def nl_attention(ga, x):
    """GlobalAttention on (t, c, h, w) (8x8 patches, stride 8, one head): the same products and softmax."""
    t, c, h, w = x.shape
    P = ga.patch_size
    nh, nw = h // P, w // P
    D = c * P * P

    def unf(z):                                                       # tokens (t, iy, ix) x dims (c, ky, kx)
        return z.reshape(t, c, nh, P, nw, P).permute(0, 2, 4, 1, 3, 5).reshape(t * nh * nw, D)

    q, k, v = unf(ga.to_q(x)), unf(ga.to_k(x)), unf(ga.to_v(x))
    attn = torch.matmul(q, k.transpose(0, 1)) * (D ** (-0.5))
    attn = F.softmax(attn, dim=-1, dtype=attn.dtype)
    ax = torch.matmul(attn, v)
    feat = ax.reshape(t, nh, nw, c, P, P).permute(0, 3, 1, 4, 2, 5).reshape(t, c, h, w)
    return ga.conv(feat) + x


def nl_encode(net, f):
    """encode() from the extractor features f (t, c, h, w): f + conv_upsample(attention(conv_downsample(f)))."""
    return f + nl_up(net, nl_attention(net.global_attention, nl_down(net, f)))


def _warp(x, flow):
    from .blocks.spynet import flow_warp
    return flow_warp(x, flow.permute(0, 2, 3, 1))


def nl_prop(p, feat, flows, backward, frames=None, cl=False):
    """Propagation on (t, c, h, w), flows (t-1, 2, h, w) -> list of (1, c, h, w) per frame. frames: forward
    direction only up to the last frame needed. cl: the conv inputs in channels_last."""
    t = feat.shape[0]
    order = range(t - 1, -1, -1) if backward else range(0, t if frames is None else max(frames) + 1)
    outs = {}
    fp = feat.new_zeros((1,) + feat.shape[1:])
    for i in order:
        if backward and i < t - 1:
            fp = _warp(fp, flows[i:i + 1])
        elif not backward and i > 0:
            fp = _warp(fp, flows[i - 1:i])
        z = torch.cat([feat[i:i + 1], fp], dim=1)
        fp = p.lrelu(p.conv_downchan(z.contiguous(memory_format=CL) if cl else z))
        fp = p.resblock_bcakward2d(fp)
        outs[i] = fp
    return outs


def nl_tsp(ref, left, right):
    """get_tsp(ref, [left, right]) for all frames at once (a frame without a neighbour on one side passes itself)."""
    ref = mean5(ref)
    diff = torch.zeros_like(ref)
    for nb in (mean5(left), mean5(right)):
        diff = diff + (nb - ref).pow(2)
    diff = diff / (2 * 1.0 * 1.0)
    return torch.exp(-torch.sqrt(torch.sum(diff, dim=1, keepdim=True)))


def nl_stage(net, lrs, f, ff, fb, frames=None):
    """one_stage on a clip (t, 3, h, w) with its extractor features f (t, c, h, w) and flows ff, fb (t-1, 2, h, w)
    (ff not needed when frames is given and is (0,)). frames: the output frames needed (None: all)."""
    t = lrs.shape[0]
    keep = list(range(t)) if frames is None else list(frames)
    feat = nl_encode(net, f)
    cl = getattr(net, "_cl", False)
    bwd = nl_prop(net.backward_propagation, feat, fb, True, cl=cl)
    fwd = nl_prop(net.forward_propagation, feat, ff, False, keep, cl=cl)
    with torch.no_grad():
        ref, left, right = [], [], []
        for i in keep:
            this = feat[i:i + 1]
            ref.append(this)
            left.append(this if i == 0 else _warp(fwd[i - 1], ff[i - 1:i]))
            right.append(this if i == t - 1 else _warp(bwd[i + 1], fb[i:i + 1]))
        tsp = nl_tsp(torch.cat(ref), torch.cat(left), torch.cat(right))
    x = torch.cat([torch.cat([bwd[i] for i in keep]), torch.cat([fwd[i] for i in keep]), tsp], 1)
    fu = net.fusion
    fused = net.lrelu(F.conv2d(_fmt(net, x), _w(net, "fusion", fu.weight[:, :, 0]), fu.bias))
    return net.srn(fused) + lrs[keep]


def nl_flows(net, a, b):
    """(flows from a to b as SpyNet(ref=a, supp=b)) for batches of frames."""
    return net.spynet(a, b)


def nl_forward(net, lrs):
    """The whole network on one clip (t, 3, h, w) -> (t, 3, h, w): one_stage twice."""
    for _ in range(2):
        fb = nl_flows(net, lrs[:-1], lrs[1:])
        ff = nl_flows(net, lrs[1:], lrs[:-1])
        lrs = nl_stage(net, lrs, nl_extract(net, lrs), ff, fb)
    return lrs


def nl_emit0(net, lrs, f, ff, fb):
    """The benchmark step: frame 0 of the clip, from stage-1 inputs whose features and flows are given."""
    out1 = nl_stage(net, lrs, f, ff, fb)
    fb2 = nl_flows(net, out1[:-1], out1[1:])
    return nl_stage(net, out1, nl_extract(net, out1), None, fb2, frames=(0,))
