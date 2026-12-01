"""The einops Rearrange layers of VRT as plain permutes (no weights, so the nn.Sequential indices and weight names of
the authors stay the same)."""
import torch.nn as nn


class ToChannelsLast(nn.Module):
    """'n c d h w -> n d h w c'"""

    def forward(self, x):
        return x.permute(0, 2, 3, 4, 1)


class ToChannelsFirst(nn.Module):
    """'n d h w c -> n c d h w'"""

    def forward(self, x):
        return x.permute(0, 4, 1, 2, 3)


class SpaceToDepth(nn.Module):
    """'n c d (h neih) (w neiw) -> n d h w (neiw neih c)', neih = neiw = 2"""

    def forward(self, x):
        n, c, d, hh, ww = x.shape
        x = x.reshape(n, c, d, hh // 2, 2, ww // 2, 2)              # n c d h neih w neiw
        return x.permute(0, 2, 3, 5, 6, 4, 1).reshape(n, d, hh // 2, ww // 2, 4 * c)


class DepthToSpace(nn.Module):
    """'n (neiw neih c) d h w -> n d (h neih) (w neiw) c', neih = neiw = 2"""

    def forward(self, x):
        n, cc, d, h, w = x.shape
        x = x.reshape(n, 2, 2, cc // 4, d, h, w)                    # n neiw neih c d h w
        return x.permute(0, 4, 5, 2, 6, 1, 3).reshape(n, d, 2 * h, 2 * w, cc // 4)
