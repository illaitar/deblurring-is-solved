"""The EVS block of EVSSM (models/EVSSM.py of the authors): LayerNorm, SS2D (one-direction visual state space scan
inside 384/192/96 windows), EDFFN (gated FFN with a learned filter on the FFT of 8x8 patches). Names as the authors'.

windows="block" (the authors' release): the whole SS2D residual runs on overlapping windows of the block input,
averaged (EVS._boxes). windows="scan" (the UniMotionDeblur release, basicsr/archs/EVSSM_arch.py of the DeepRFTv3 fork):
SS2D's projections and 3x3 conv run on the whole map, only the selective scan runs in windows (blocks/windows.py)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import selective_scan
from .windows import partition, reverse


class WithBias_LayerNorm(nn.Module):
    """The authors' 'WithBias' LayerNorm: RMS normalisation (no mean subtraction), scale and bias."""

    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.body(x.permute(0, 2, 3, 1).reshape(b, h * w, c))
        return y.view(b, h, w, c).permute(0, 3, 1, 2)


class EDFFN(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.patch_size = 8
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.fft = nn.Parameter(torch.ones(dim, 1, 1, 8, 5))
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = self.project_out(F.gelu(x1) * x2)
        b, c, h, w = x.shape
        p = self.patch_size
        x = F.pad(x, (0, -w % p, 0, -h % p), mode="reflect")
        H, W = x.shape[-2:]
        xp = x.view(b, c, H // p, p, W // p, p).permute(0, 1, 2, 4, 3, 5)
        xp = torch.fft.irfft2(torch.fft.rfft2(xp.float()) * self.fft, s=(p, p))
        x = xp.permute(0, 1, 2, 4, 3, 5).reshape(b, c, H, W)
        return x[:, :, :h, :w]


class SS2D(nn.Module):
    """patch (the UniMotionDeblur release): the selective scan runs in patch x patch windows of maps larger than
    patch (blocks/windows.py; a side shorter than patch keeps its length); None: over the whole input."""

    def __init__(self, d_model, d_state=8, d_conv=3, expand=2.0, bias=False, conv_bias=True, patch=None):
        super().__init__()
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.patch = patch
        r = self.dt_rank + 2 * d_state
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner,
                                bias=conv_bias)
        self.act = nn.GELU()
        self.x_proj_weight = nn.Parameter(torch.empty(1, r, self.d_inner))
        self.x_conv = nn.Conv1d(r, r, 7, padding=3, groups=r)
        self.dt_projs_weight = nn.Parameter(torch.empty(1, self.d_inner, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(1, self.d_inner))
        self.A_logs = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.Ds = nn.Parameter(torch.empty(self.d_inner))
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward_core(self, x):
        B, _, H, W = x.shape
        L = H * W
        xs = x.view(B, 1, -1, L)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        x_dbl = self.x_conv(x_dbl.squeeze(1)).unsqueeze(1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.reshape(B, 1, -1, L), self.dt_projs_weight)
        return selective_scan(xs.float().view(B, -1, L), dts.contiguous().float().view(B, -1, L),
                              -torch.exp(self.A_logs.float()).view(-1, self.d_state),
                              Bs.float().view(B, 1, -1, L), Cs.float().view(B, 1, -1, L),
                              self.Ds.float().view(-1), self.dt_projs_bias.float().view(-1))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        B, H, W, _ = x.shape
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        win = self.patch is not None and (H > self.patch or W > self.patch)
        if win:
            p, q = min(H, self.patch), min(W, self.patch)
            x, counts = partition(x, p, q)
        b, _, h, w = x.shape
        y = self.forward_core(x).transpose(1, 2).contiguous().view(b, h, w, -1)
        if win:
            y = reverse(y.permute(0, 3, 1, 2), counts, p, q, H, W).permute(0, 2, 3, 1)
        y = self.out_norm(y) * F.gelu(z)
        return self.out_proj(y).permute(0, 3, 1, 2)


class EVS(nn.Module):
    """x -> (transpose if idx even, flip H and W if idx odd; the authors never undo it) -> SS2D residual -> EDFFN
    residual. windows "block": the SS2D residual in overlapping windows of `patch`, averaged (the authors' grids; batch
    1 only, as the authors' code); "scan": SS2D on the whole map, its scan in windows of `patch` (UniMotionDeblur)."""

    def __init__(self, dim, ffn_expansion_factor=3, bias=False, idx=0, patch=128, windows="block"):
        super().__init__()
        self.idx = idx
        self.windows = windows
        self.norm1 = LayerNorm(dim)
        self.attn = SS2D(d_model=dim, patch=patch if windows == "scan" else None)
        self.norm2 = LayerNorm(dim)
        self.ffn = EDFFN(dim, ffn_expansion_factor, bias)
        self.kernel_size = (patch, patch)

    def _boxes(self, h, w):
        k1, k2 = min(h, self.kernel_size[0]), min(w, self.kernel_size[1])
        nr, nc = (h - 1) // k1 + 1, (w - 1) // k2 + 1
        step_j = k2 if nc == 1 else math.ceil((w - k2) / (nc - 1) - 1e-8)
        step_i = k1 if nr == 1 else math.ceil((h - k1) / (nr - 1) - 1e-8)
        boxes, i, last_i = [], 0, False
        while i < h and not last_i:
            j, last_j = 0, False
            if i + k1 >= h:
                i, last_i = h - k1, True
            while j < w and not last_j:
                if j + k2 >= w:
                    j, last_j = w - k2, True
                boxes.append((i, j))
                j += step_j
            i += step_i
        return k1, k2, boxes

    def forward(self, x):
        if self.idx % 2 == 1:
            x = torch.flip(x, dims=(-2, -1)).contiguous()
        else:
            x = torch.transpose(x, -2, -1).contiguous()
        if self.windows == "scan":
            x = x + self.attn(self.norm1(x))
            return x + self.ffn(self.norm2(x))
        b, c, h, w = x.shape
        assert b == 1, "EVSSM runs one frame at a time (the authors' window code)"
        k1, k2, boxes = self._boxes(h, w)
        parts = torch.cat([x[:, :, i:i + k1, j:j + k2] for i, j in boxes], dim=0)
        outs = parts + self.attn(self.norm1(parts))
        preds = torch.zeros((b, c, h, w), device=x.device)
        cnt = torch.zeros((b, 1, h, w), device=x.device)
        for m, (i, j) in enumerate(boxes):
            preds[0, :, i:i + k1, j:j + k2] += outs[m]
            cnt[0, 0, i:i + k1, j:j + k2] += 1.0
        x = preds / cnt
        return x + self.ffn(self.norm2(x))


def orient(x, n):
    """Undo the transposes and flips that n EVS blocks (idx 0..n-1) leave on a feature map."""
    if (n + 1) // 2 % 2:
        x = x.transpose(-2, -1)
    if n // 2 % 2:
        x = x.flip(-2, -1)
    return x
