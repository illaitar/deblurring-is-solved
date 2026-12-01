"""BIMNet (the authors' models/archs/liteFlowNet.py: LiteFlowNet trained for blurry frames): the flow from the current
blurry frame to the previous one. The CuPy correlation layer is written in plain PyTorch (correlation())."""
import torch
import torch.nn as nn
import torch.nn.functional as F

_GRID = {}


def warp(x, flow):
    """Backward warp of x by flow (pixels), bilinear, zeros outside (the authors' warp)."""
    key = (tuple(flow.shape), flow.device)
    if key not in _GRID:
        b, _, h, w = flow.shape
        gx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(b, -1, h, -1)   # on the CPU, as the authors
        gy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(b, -1, -1, w)   # (CUDA linspace differs by an ulp)
        _GRID[key] = torch.cat([gx, gy], 1).to(flow.device)
    flow = torch.cat([flow[:, 0:1] / ((x.size(3) - 1.0) / 2.0), flow[:, 1:2] / ((x.size(2) - 1.0) / 2.0)], 1)
    return F.grid_sample(x, (_GRID[key] + flow).permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros",
                         align_corners=True)


def correlation(first, second, stride, exact=True):
    """The 7x7 cost volume of the authors' CuPy kernel (torch_correlation_C11.py): output (b, 49, ceil(h/s), ceil(w/s)),
    channel (dy + 3) * 7 + (dx + 3) = mean over channels of first[y*s, x*s] * second[y*s + dy*s, x*s + dx*s], zeros
    outside. exact=False: one torch sum (faster, differs by float rounding, which the recurrence amplifies)."""
    b, c, h, w = first.shape
    ho, wo = -(-h // stride), -(-w // stride)
    p = 3 * stride
    sec = F.pad(second, (p, p, p, p))
    f1 = first[:, :, ::stride, ::stride]
    f2 = torch.stack([sec[:, :, p + dy * stride:p + dy * stride + stride * (ho - 1) + 1:stride,
                          p + dx * stride:p + dx * stride + stride * (wo - 1) + 1:stride]
                      for dy in range(-3, 4) for dx in range(-3, 4)], 1)            # (b, 49, c, ho, wo)
    if not exact or c % 32:
        return (f1[:, None] * f2).sum(2) / c
    # the kernel's order of operations: 32 threads, thread k sums channels k, k + 32, ... with fused multiply-adds
    # (emulated in float64, then rounded once), then thread 0 adds the 32 partial sums in order and divides by c
    a = f1.double().view(b, 1, c // 32, 32, ho, wo)
    f2 = f2.view(b, 49, c // 32, 32, ho, wo)
    part = (a[:, :, 0] * f2[:, :, 0].double()).float()
    for m in range(1, c // 32):
        part = (a[:, :, m] * f2[:, :, m].double() + part.double()).float()
    tot = part[:, :, 0]
    for k in range(1, 32):
        tot = tot + part[:, :, k]
    return tot / c


def _lrelu():
    return nn.LeakyReLU(inplace=False, negative_slope=0.1)


_BACK = [0.0, 0.0, 10.0, 5.0, 2.5, 1.25, 0.625]
_K = [0, 0, 7, 5, 5, 3, 3]
_P = [0, 0, 3, 2, 2, 1, 1]


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.moduleOne = nn.Sequential(nn.Conv2d(3, 32, 7, 1, 3), _lrelu())
        self.moduleTwo = nn.Sequential(nn.Conv2d(32, 32, 3, 2, 1), _lrelu(), nn.Conv2d(32, 32, 3, 1, 1), _lrelu(),
                                       nn.Conv2d(32, 32, 3, 1, 1), _lrelu())
        self.moduleThr = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1), _lrelu(), nn.Conv2d(64, 64, 3, 1, 1), _lrelu())
        self.moduleFou = nn.Sequential(nn.Conv2d(64, 96, 3, 2, 1), _lrelu(), nn.Conv2d(96, 96, 3, 1, 1), _lrelu())
        self.moduleFiv = nn.Sequential(nn.Conv2d(96, 128, 3, 2, 1), _lrelu())
        self.moduleSix = nn.Sequential(nn.Conv2d(128, 192, 3, 2, 1), _lrelu())

    def forward(self, x):
        one = self.moduleOne(x)
        two = self.moduleTwo(one)
        thr = self.moduleThr(two)
        fou = self.moduleFou(thr)
        fiv = self.moduleFiv(fou)
        return [one, two, thr, fou, fiv, self.moduleSix(fiv)]


def _main(cin, level):
    return nn.Sequential(nn.Conv2d(cin, 128, 3, 1, 1), _lrelu(), nn.Conv2d(128, 64, 3, 1, 1), _lrelu(),
                         nn.Conv2d(64, 32, 3, 1, 1), _lrelu(), nn.Conv2d(32, 2, _K[level], 1, _P[level]))


def _feat2(level):
    if level != 2:
        return nn.Sequential()
    return nn.Sequential(nn.Conv2d(32, 64, 1, 1, 0), _lrelu())


class Matching(nn.Module):
    def __init__(self, level):
        super().__init__()
        self.back = _BACK[level]
        self.moduleFeat = _feat2(level)
        self.moduleUpflow = None if level == 6 else nn.ConvTranspose2d(2, 2, 4, 2, 1, bias=False, groups=2)
        self.moduleUpcorr = None if level >= 4 else nn.ConvTranspose2d(49, 49, 4, 2, 1, bias=False, groups=49)
        self.moduleMain = _main(49, level)

    def forward(self, first, second, f1, f2, flow):
        f1, f2 = self.moduleFeat(f1), self.moduleFeat(f2)
        if flow is not None:
            flow = self.moduleUpflow(flow)
            f2 = warp(f2, flow * self.back)
        if self.moduleUpcorr is None:
            corr = F.leaky_relu(correlation(f1, f2, 1), 0.1)
        else:
            corr = self.moduleUpcorr(F.leaky_relu(correlation(f1, f2, 2), 0.1))
        return (flow if flow is not None else 0.0) + self.moduleMain(corr)


class Subpixel(nn.Module):
    def __init__(self, level):
        super().__init__()
        self.back = _BACK[level]
        self.moduleFeat = _feat2(level)
        self.moduleMain = _main([0, 0, 130, 130, 194, 258, 386][level], level)

    def forward(self, first, second, f1, f2, flow):
        f1, f2 = self.moduleFeat(f1), self.moduleFeat(f2)
        f2 = warp(f2, flow * self.back)
        return flow + self.moduleMain(torch.cat([f1, f2, flow], 1))


class Regularization(nn.Module):
    def __init__(self, level):
        super().__init__()
        self.back = _BACK[level]
        k, p, d = _K[level], _P[level], [0, 0, 49, 25, 25, 9, 9][level]
        self.unfold = k
        self.moduleFeat = nn.Sequential() if level >= 5 else nn.Sequential(
            nn.Conv2d([0, 0, 32, 64, 96, 128, 192][level], 128, 1, 1, 0), _lrelu())
        self.moduleMain = nn.Sequential(
            nn.Conv2d([0, 0, 131, 131, 131, 131, 195][level], 128, 3, 1, 1), _lrelu(),
            nn.Conv2d(128, 128, 3, 1, 1), _lrelu(), nn.Conv2d(128, 64, 3, 1, 1), _lrelu(),
            nn.Conv2d(64, 64, 3, 1, 1), _lrelu(), nn.Conv2d(64, 32, 3, 1, 1), _lrelu(),
            nn.Conv2d(32, 32, 3, 1, 1), _lrelu())
        if level >= 5:
            self.moduleDist = nn.Sequential(nn.Conv2d(32, d, k, 1, p))
        else:
            self.moduleDist = nn.Sequential(nn.Conv2d(32, d, (k, 1), 1, (p, 0)), nn.Conv2d(d, d, (1, k), 1, (0, p)))
        self.moduleScaleX = nn.Conv2d(d, 1, 1, 1, 0)
        self.moduleScaleY = nn.Conv2d(d, 1, 1, 1, 0)

    def forward(self, first, second, f1, f2, flow):
        diff = (first - warp(second, flow * self.back)).pow(2.0).sum(1, True).sqrt().detach()
        b = flow.size(0)
        dist = self.moduleDist(self.moduleMain(torch.cat(
            [diff, flow - flow.view(b, 2, -1).mean(2, True).view(b, 2, 1, 1), self.moduleFeat(f1)], 1)))
        dist = dist.pow(2.0).neg()
        dist = (dist - dist.max(1, True)[0]).exp()
        div = dist.sum(1, True).reciprocal()
        pad = (self.unfold - 1) // 2
        sx = self.moduleScaleX(dist * F.unfold(flow[:, 0:1], self.unfold, padding=pad).view_as(dist)) * div
        sy = self.moduleScaleY(dist * F.unfold(flow[:, 1:2], self.unfold, padding=pad).view_as(dist)) * div
        return torch.cat([sx, sy], 1)


class BIMNet(nn.Module):
    """forward(first, second in [0, 1], h and w multiples of 32) -> flow (b, 2, h/4, w/4) in pixels of the full frame
    scale x 1/4 (the authors' Network.forward, output x 20)."""

    def __init__(self):
        super().__init__()
        self.moduleFeatures = Features()
        self.moduleMatching = nn.ModuleList([Matching(lv) for lv in [2, 3, 4, 5, 6]])
        self.moduleSubpixel = nn.ModuleList([Subpixel(lv) for lv in [2, 3, 4, 5, 6]])
        self.moduleRegularization = nn.ModuleList([Regularization(lv) for lv in [2, 3, 4, 5, 6]])

    def forward(self, first, second):
        ff, fs = self.moduleFeatures(first), self.moduleFeatures(second)
        first, second = [first], [second]
        for lv in [1, 2, 3, 4, 5]:
            size = (ff[lv].size(2), ff[lv].size(3))
            first.append(F.interpolate(first[-1], size=size, mode="bilinear", align_corners=False))
            second.append(F.interpolate(second[-1], size=size, mode="bilinear", align_corners=False))
        flow = None
        for lv in [-1, -2, -3, -4, -5]:
            a = (first[lv], second[lv], ff[lv], fs[lv])
            flow = self.moduleMatching[lv](*a, flow)
            flow = self.moduleSubpixel[lv](*a, flow)
            flow = self.moduleRegularization[lv](*a, flow)
        return flow * 20.0
