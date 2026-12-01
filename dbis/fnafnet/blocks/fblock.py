"""The block of F-NAFNet (WNAFBlock_ffc3_gelu_sin_2block of the authors): a NAFBlock whose channel attention averages
over fixed windows, plus two Res-FFT branches (fft_bench_complex_mlp: rfft2 over windows, complex 2-layer MLP with GELU
on the stacked real and imaginary parts, irfft2) passed through sin. Window split with edge windows exactly as the
authors' window_partitionx / window_reversex (win_util.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def norm(x, weight, bias, eps=1e-6):
    """LayerNorm over the channels of an NCHW tensor (the authors' LayerNorm2d)."""
    mu = x.mean(1, keepdim=True)
    var = (x - mu).pow(2).mean(1, keepdim=True)
    y = (x - mu) / (var + eps).sqrt()
    return weight.view(1, -1, 1, 1) * y + bias.view(1, -1, 1, 1)


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(c))
        self.bias = nn.Parameter(torch.empty(c))
        self.eps = eps

    def forward(self, x):
        return norm(x, self.weight, self.bias, self.eps)


def _part(x, k):
    b, c, h, w = x.shape
    return x.view(b, c, h // k, k, w // k, k).permute(0, 2, 4, 1, 3, 5).reshape(-1, c, k, k)


def _rev(win, k, h, w):
    c = win.shape[1]
    return win.view(-1, h // k, w // k, c, k, k).permute(0, 3, 1, 4, 2, 5).reshape(-1, c, h, w)


def partition(x, k):
    """k x k windows of x; the right / bottom border is covered by windows aligned to the far edge (overlapping)."""
    H, W = x.shape[-2:]
    h, w = k * (H // k), k * (W // k)
    parts = [_part(x[..., :h, :w], k)]
    if w != W:
        parts.append(_part(x[..., :h, -k:], k))
    if h != H:
        parts.append(_part(x[..., -k:, :w], k))
    if h != H and w != W:
        parts.append(x[..., -k:, -k:])
    n = [p.shape[0] for p in parts]
    return torch.cat(parts, 0), n


def reverse(win, k, H, W, n):
    """Inverse of partition(): the main grid, then the edge windows overwrite the border strips."""
    h, w = k * (H // k), k * (W // k)
    seg = list(torch.split(win, n, 0))
    main = _rev(seg.pop(0), k, h, w)
    if h == H and w == W:
        return main
    res = main.new_zeros(main.shape[0], main.shape[1], H, W)
    res[..., :h, :w] = main
    r = _rev(seg.pop(0), k, h, k) if w != W else None
    d = _rev(seg.pop(0), k, k, w) if h != H else None
    if r is not None and d is not None:
        res[..., h:, w:] = seg.pop(0)[..., h - H:, w - W:]
    if r is not None:
        res[..., :h, w:] = r[..., w - W:]
    if d is not None:
        res[..., h:, :w] = d[..., h - H:, :]
    return res


class FFTMLP(nn.Module):
    """Res-FFT branch: per window, rfft2 -> complex linear -> GELU on [real; imag] -> complex linear -> irfft2."""

    def __init__(self, dim, dw=2, window_size=None):
        super().__init__()
        hid = dim * dw
        self.window_size = window_size
        self.complex_weight1_real = nn.Parameter(torch.empty(dim, hid))
        self.complex_weight1_imag = nn.Parameter(torch.empty(dim, hid))
        self.complex_weight2_real = nn.Parameter(torch.empty(hid, dim))
        self.complex_weight2_imag = nn.Parameter(torch.empty(hid, dim))
        self.b1_real = nn.Parameter(torch.empty(1, 1, 1, hid))
        self.b1_imag = nn.Parameter(torch.empty(1, 1, 1, hid))
        self.b2_real = nn.Parameter(torch.empty(1, 1, 1, dim))
        self.b2_imag = nn.Parameter(torch.empty(1, 1, 1, dim))

    def forward(self, x):
        H, W = x.shape[-2:]
        k = self.window_size
        win = k is not None and (H != k or W != k)
        if win:
            x, n = partition(x, k)
        y = torch.fft.rfft2(x, norm="backward").permute(0, 2, 3, 1)
        y = y @ torch.complex(self.complex_weight1_real, self.complex_weight1_imag) \
            + torch.complex(self.b1_real, self.b1_imag)
        y = F.gelu(torch.cat([y.real, y.imag], 1))
        yr, yi = y.chunk(2, 1)
        y = torch.complex(yr, yi) @ torch.complex(self.complex_weight2_real, self.complex_weight2_imag) \
            + torch.complex(self.b2_real, self.b2_imag)
        y = y.permute(0, 3, 1, 2)
        if win:
            return reverse(torch.fft.irfft2(y, s=(k, k), norm="backward"), k, H, W, n)
        return torch.fft.irfft2(y, s=(H, W), norm="backward")


class FBlock(nn.Module):
    """F-NAFBlock. window_size: window of the channel attention; window_size_fft: window of the FFT branches (-1: none,
    None: whole map)."""

    def __init__(self, c, window_size=8, window_size_fft=-1):
        super().__init__()
        dw = 2 * c
        self.window_size, self.window_size_fft = window_size, window_size_fft
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(c, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.fft = window_size_fft is None or window_size_fft >= 0
        if self.fft:
            self.fft_block1 = FFTMLP(c, 2, window_size_fft)
            self.fft_block2 = FFTMLP(c, 2, window_size_fft)
        self.conv4 = nn.Conv2d(c, 2 * c, 1)
        self.conv5 = nn.Conv2d(c, c, 1)
        self.gamma = nn.Parameter(torch.empty(1, c, 1, 1))
        self.beta = nn.Parameter(torch.empty(1, c, 1, 1))

    def forward(self, inp):
        x_ = self.norm1(inp)
        a, b = self.conv2(self.conv1(x_)).chunk(2, 1)
        x = a * b
        H, W = x.shape[-2:]
        k = self.window_size
        if k is not None and (H != k or W != k):
            x, n = partition(x, k)
            x = reverse(x * self.sca(x), k, H, W, n)
        else:
            x = x * self.sca(x)
        x = self.conv3(x)
        if self.fft:
            x = x + torch.sin(self.fft_block1(x_))
        y = inp + x * self.beta
        n2 = self.norm2(y)
        a, b = self.conv4(n2).chunk(2, 1)
        x = self.conv5(a * b)
        if self.fft:
            x = torch.sin(self.fft_block2(n2)) + x
        return y + x * self.gamma
