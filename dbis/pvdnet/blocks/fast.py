"""dbisf-PVDNet: the fast inference path of PVDNet (net.py, PVDNet(fast=True)). The same modules and weights as dbis-PVDNet,
other arithmetic:
  BIMNet       both frames through the feature pyramid in one batch-2 call; the 7x7 cost volume as 49 shifted
               products summed over channels in one torch expression (float32 sums; compiled into few kernels) instead
               of the emulation of the authors' CuPy kernel order; convolutions in float16 (autocast) when bim_fp16, the
               flow itself (its upsampling, the regularization's softmax and flow scaling) in float32; the warp grid made
               on the GPU
  pixel volume one expression for the 25 offsets (index gather + masks, the same values as the authors' code)
  restoration  float16 autocast, channels_last
Everything is written so that torch.compile (with CUDA graphs) takes the whole step as one graph."""
import torch
import torch.nn.functional as F


def _cast(x, half):
    return x.half() if half else x.float()


def warp(x, flow):
    """Backward warp of x by flow (pixels), bilinear, zeros outside (the authors' warp), in float32."""
    b, _, h, w = flow.shape
    gx = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, w).expand(b, h, w)
    gy = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, h, 1).expand(b, h, w)
    grid = torch.stack([gx + flow[:, 0] / ((x.size(3) - 1.0) / 2.0), gy + flow[:, 1] / ((x.size(2) - 1.0) / 2.0)], 3)
    return F.grid_sample(x.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)


def correlation(first, second, stride):
    """The authors' 7x7 cost volume: (b, 49, ceil(h/s), ceil(w/s)), channel (dy+3)*7 + (dx+3) = mean over channels of
    first[y*s, x*s] * second[y*s + dy*s, x*s + dx*s], zeros outside; float32 sums."""
    b, c, h, w = first.shape
    ho, wo = -(-h // stride), -(-w // stride)
    p = 3 * stride
    sec = F.pad(second, (p, p, p, p)).float()
    a = first[:, :, ::stride, ::stride].float()
    outs = []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            s = sec[:, :, p + dy * stride:p + dy * stride + stride * (ho - 1) + 1:stride,
                    p + dx * stride:p + dx * stride + stride * (wo - 1) + 1:stride]
            outs.append((a * s).sum(1))
    return torch.stack(outs, 1) * (1.0 / c)


def _matching(m, f1, f2, flow, half):
    f1, f2 = m.moduleFeat(f1), m.moduleFeat(f2)
    if flow is not None:
        with torch.autocast("cuda", enabled=False):
            flow = m.moduleUpflow(flow.float())
        f2 = warp(f2, flow * m.back)
    if m.moduleUpcorr is None:
        corr = F.leaky_relu(correlation(f1, f2, 1), 0.1)
    else:
        corr = m.moduleUpcorr(_cast(F.leaky_relu(correlation(f1, f2, 2), 0.1), half))
    res = m.moduleMain(_cast(corr, half)).float()
    return res if flow is None else flow + res


def _subpixel(m, f1, f2, flow, half):
    f1, f2 = m.moduleFeat(f1), m.moduleFeat(f2)
    f2 = warp(f2, flow * m.back)
    x = torch.cat([_cast(f1, half), _cast(f2, half), _cast(flow, half)], 1)
    return flow + m.moduleMain(x).float()


def _regularization(m, first, second, f1, flow, half):
    diff = (first - warp(second, flow * m.back)).pow(2.0).sum(1, True).sqrt()
    b = flow.size(0)
    x = torch.cat([_cast(diff, half), _cast(flow - flow.view(b, 2, -1).mean(2, True).view(b, 2, 1, 1), half),
                   _cast(m.moduleFeat(f1), half)], 1)
    dist = m.moduleDist(m.moduleMain(x)).float()
    with torch.autocast("cuda", enabled=False):
        dist = dist.pow(2.0).neg()
        dist = (dist - dist.max(1, True)[0]).exp()
        div = dist.sum(1, True).reciprocal()
        pad = (m.unfold - 1) // 2
        sx = m.moduleScaleX(dist * F.unfold(flow[:, 0:1], m.unfold, padding=pad).view_as(dist)) * div
        sy = m.moduleScaleY(dist * F.unfold(flow[:, 1:2], m.unfold, padding=pad).view_as(dist)) * div
    return torch.cat([sx, sy], 1)


def features(m, x, half):
    """BIMNet's feature pyramid of one frame x (b, 3, h, w) in [0, 1] (h, w multiples of 32) -> 6 tensors (float16
    when half). In a stream each frame's pyramid is made once and reused as the "previous frame" of the next step."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        if half:
            x = x.contiguous(memory_format=torch.channels_last)
        return tuple(m.moduleFeatures(x))


def bimnet(m, first, second, half, ff=None, fs=None):
    """BIMNet.forward of blocks/bimnet.py, fast: first, second (b, 3, h, w) in [0, 1] -> flow (float32). ff, fs: their
    feature pyramids if already made (features()), else made here (both frames in one batch-2 call)."""
    b = first.shape[0]
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        both = torch.cat([first, second], 0)
        if ff is None or fs is None:
            feats = features(m, both, half)
            ff = [f[:b] for f in feats]
            fs = [f[b:] for f in feats]
        imgs = [both.float()]
        for lv in [1, 2, 3, 4, 5]:
            imgs.append(F.interpolate(imgs[-1], size=(ff[lv].size(2), ff[lv].size(3)), mode="bilinear",
                                      align_corners=False))
        flow = None
        for lv in [-1, -2, -3, -4, -5]:
            fi, se = imgs[lv][:b], imgs[lv][b:]
            flow = _matching(m.moduleMatching[lv], ff[lv], fs[lv], flow, half)
            flow = _subpixel(m.moduleSubpixel[lv], ff[lv], fs[lv], flow, half)
            flow = _regularization(m.moduleRegularization[lv], fi, se, ff[lv], flow, half)
    return flow * 20.0


def _gray(x):
    return 0.2989 * x[:, 0] + 0.5870 * x[:, 1] + 0.1140 * x[:, 2]           # (b, h, w)


def pixel_volume(img, flow, pad, ksize=5):
    """blocks/pixel_volume.py pixel_volume as one expression: (b, ksize^2, h, w), the same values. Output pixel (y, x),
    offset (i, j) (channel (i + hk) * ksize + (j + hk)) reads the source pixel s = (y - j, x - i) (0 if s is outside the
    frame): at its flow target (truncated) + (j, i) the gray previous restored frame if that lies in [1, W-2] x [1, H-2],
    else the gray current blurry frame at (y, x)."""
    b, _, H, W = img.shape
    hk = ksize // 2
    gy = torch.arange(H, device=flow.device, dtype=torch.float32).view(1, H, 1)
    gx = torch.arange(W, device=flow.device, dtype=torch.float32).view(1, 1, W)
    xi = (gx + flow[:, 0].float()).to(torch.int32)
    yi = (gy + flow[:, 1].float()).to(torch.int32)
    flat = _gray(img.float()).reshape(b, H * W)
    pg = _gray(pad.float())
    XI = F.pad(xi, (hk, hk, hk, hk))
    YI = F.pad(yi, (hk, hk, hk, hk))
    inside = F.pad(torch.ones_like(xi, dtype=torch.bool), (hk, hk, hk, hk))
    out = []
    for i in range(-hk, hk + 1):
        for j in range(-hk, hk + 1):
            sy, sx = slice(hk - j, hk - j + H), slice(hk - i, hk - i + W)
            x0, y0, ins = XI[:, sy, sx] + i, YI[:, sy, sx] + j, inside[:, sy, sx]
            ok = (x0 >= 1) & (x0 <= W - 2) & (y0 >= 1) & (y0 <= H - 2)
            idx = (y0.clamp(0, H - 1) * W + x0.clamp(0, W - 1)).long().reshape(b, -1)
            g = torch.gather(flat, 1, idx).view(b, H, W)
            out.append(torch.where(ins, torch.where(ok, g, pg), torch.zeros_like(pg)))
    return torch.stack(out, 1)


def restoration(r, PV, I_prev, I_curr, I_next, half):
    """Restoration.forward of blocks/restoration.py under float16 autocast (when half), channels_last."""
    cl = torch.channels_last
    with torch.autocast("cuda", dtype=torch.float16, enabled=half):
        im = torch.cat((I_curr, I_prev, I_next), 1)
        n = torch.cat((r.PV_dec(PV.contiguous(memory_format=cl)), r.img_dec(im.contiguous(memory_format=cl))), 1)
        d0 = r.d0(n)
        d1 = r.d1(d0)
        temp = r.temp(d1)
        n = temp
        for rb in r.RBs:
            n = n + rb(n)
        n = r.RB_end(n) + temp
        n = r.dconv1_end(r.dconv1(n) + d1)
        n = r.dconv2_end(r.dconv2(n) + d0)
        out = r.end(n)
    return I_curr + out.float()


def feat(net, x):
    """The BIMNet pyramid of frame x (b, 3, h, w) in [0, 1] (cropped to a multiple of 32 as volume() does)."""
    _, _, h, w = x.shape
    return features(net.BIMNet, x[:, :, :h - h % 32, :w - w % 32], net.bim_fp16)


def step(net, p, c, n, d, fp=None):
    """One frame of the fast path. p, c, n: blurry frames t-1, t, t+1 (b, 3, h, w) float32 in [0, 1], h and w multiples
    of 4; d: the previous restored frame in [-1, 1] (the state); fp: feat(net, p) if known (the cache of the stream).
    -> (restored frame in [-1, 1] = the next state, the same in [0, 1], feat(net, c) for the next step)."""
    _, _, h, w = c.shape
    rh, rw = h - h % 32, w - w % 32
    fc = feat(net, c)
    if fp is None:
        fp = feat(net, p)
    flow = bimnet(net.BIMNet, c[:, :, :rh, :rw], p[:, :, :rh, :rw], net.bim_fp16, fc, fp)
    flow = F.interpolate(flow, size=(rh, rw), mode="bilinear", align_corners=False)
    if rh != h or rw != w:
        flow = F.pad(flow, (0, w - rw, 0, h - rh, 0, 0, 0, 0))
    P, Cc, N = p * 2.0 - 1.0, c * 2.0 - 1.0, n * 2.0 - 1.0
    PV = pixel_volume(d, flow, Cc, net.PV_ksize)
    out = restoration(net.PVDNet, PV, P, Cc, N, net.precision == "fp16")
    return (out, (out + 1.0) * 0.5) + tuple(fc)
