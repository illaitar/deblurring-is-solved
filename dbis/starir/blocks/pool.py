"""Local window mean of the authors' evaluation (AvgPool2d(base_size=95), from "Improving image restoration by
revisiting global information aggregation"): kernel = feature size * base // 256, cumulative-sum box filter, replicate
padded back to the input size. Stateless: the kernel follows every input shape."""
import torch.nn as nn
import torch.nn.functional as F

TRAIN_SIZE = 256


class AvgPool2d(nn.Module):
    def __init__(self, base_size):
        super().__init__()
        self.base_size = base_size

    def forward(self, x):
        n, c, h, w = x.shape
        k1 = min(h, h * self.base_size // TRAIN_SIZE)
        k2 = min(w, w * self.base_size // TRAIN_SIZE)
        s = F.pad(x.cumsum(dim=-1).cumsum(dim=-2), (1, 0, 1, 0))
        out = s[:, :, k1:, k2:] + s[:, :, :-k1, :-k2] - s[:, :, :-k1, k2:] - s[:, :, k1:, :-k2]
        out = out / (k1 * k2)
        _h, _w = out.shape[2:]
        return F.pad(out, ((w - _w) // 2, (w - _w + 1) // 2, (h - _h) // 2, (h - _h + 1) // 2), mode="replicate")
