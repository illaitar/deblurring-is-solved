"""The encoder of SwinIR (DCPT variant): conv_first, the token LayerNorm (patch_embed.norm) and the first half of the
RSTBs (encode_layers). The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.rstb import RSTB, to_tokens

RGB_MEAN = (0.4488, 0.4371, 0.4040)


class SwinIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [features after conv_first (embed_dim ch, 1/1), after the encode RSTBs
    (embed_dim ch, 1/1)], for the input replicate-padded to a multiple of the window as the benchmark pads it."""

    def __init__(self, embed_dim=180, depths=(6, 6, 6, 6, 6, 6), num_heads=(6, 6, 6, 6, 6, 6), window_size=8,
                 mlp_ratio=2.0, **_):
        super().__init__()
        self.embed_dim, self.window_size, self.num_layers = embed_dim, window_size, len(depths)
        self.mult = window_size
        self.conv_first = nn.Conv2d(3, embed_dim, 3, 1, 1)
        self.patch_embed = nn.Module()
        self.patch_embed.norm = nn.LayerNorm(embed_dim)
        self.encode_layers = nn.ModuleList([RSTB(embed_dim, depths[i], num_heads[i], window_size, mlp_ratio)
                                            for i in range(self.num_layers // 2)])
        self.feature_info = [{"num_chs": embed_dim, "reduction": 1, "module": "conv_first"},
                             {"num_chs": embed_dim, "reduction": 1, "module": "encode_layers"}]

    def pad(self, x):
        h, w = x.shape[-2:]
        m = self.mult
        return F.pad(x, (0, -w % m, 0, -h % m), mode="replicate") if (h % m or w % m) else x

    def mean(self, x):
        return torch.tensor(RGB_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)

    def encode(self, x_first):
        """x_first: output of conv_first [B, C, H, W] -> tokens [B, H*W, C] after the encode RSTBs."""
        x_size = (x_first.shape[2], x_first.shape[3])
        x = self.patch_embed.norm(to_tokens(x_first))
        for layer in self.encode_layers:
            x = layer(x, x_size)
        return x

    def forward(self, x):
        x = self.pad(x)
        f = self.conv_first(x - self.mean(x))
        t = self.encode(f)
        return [f, t.transpose(1, 2).view(f.shape)]
