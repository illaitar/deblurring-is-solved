"""The parts of FSNet (models/layers.py of the authors), in plain PyTorch with the authors' module and weight names.
Differences: einops.rearrange is written as view/permute, and AvgPool2d(base_size=80) recomputes its kernel from the
input shape on every call (the authors compute it once on the first input; for a fixed frame size that is the same)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TRAIN_SIZE = 256


class AvgPool2d(nn.Module):
    """Local mean with kernel = feature size * base_size / 256 (the authors' non-fast path, replicate auto-pad)."""

    def __init__(self, base_size=80):
        super().__init__()
        self.base_size = base_size

    def forward(self, x):
        n, c, h, w = x.shape
        k1 = min(h, h * self.base_size // TRAIN_SIZE)
        k2 = min(w, w * self.base_size // TRAIN_SIZE)
        s = F.pad(x.cumsum(dim=-1).cumsum(dim=-2), (1, 0, 1, 0))
        out = (s[:, :, k1:, k2:] + s[:, :, :-k1, :-k2] - s[:, :, :-k1, k2:] - s[:, :, k1:, :-k2]) / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")


class BasicConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride, bias=True, relu=True, transpose=False):
        super().__init__()
        if transpose:
            layers = [nn.ConvTranspose2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2 - 1,
                                         stride=stride, bias=bias)]
        else:
            layers = [nn.Conv2d(in_channel, out_channel, kernel_size, padding=kernel_size // 2, stride=stride, bias=bias)]
        if relu:
            layers.append(nn.GELU())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)
