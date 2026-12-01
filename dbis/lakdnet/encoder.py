"""The encoder of LaKDNet: embed conv, three encoder levels and the latent blocks. The full network (net.py) subclasses
it, so its modules keep the authors' names (embed, encoder_level1-3, down1_2, down2_3, down3_4, latent)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.mixerblock import Mixerblock
from .blocks.resample import Downsample


def _stage(dim, n, k, ffn, bias, ln):
    return nn.Sequential(*[Mixerblock(dim, k, ffn, bias, ln) for _ in range(n)])


class LaKDNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim ch), 1/2 (2 dim), 1/4 (4 dim), 1/8 (8 dim, after the latent
    blocks)] for the input replicate-padded to a multiple of 8."""
    mult = 8

    def __init__(self, dim=32, num_blocks=(8, 12, 12, 16), mix_kernel_size=(7, 7, 7, 7), ffn_expansion_factor=2.3,
                 bias=False, LayerNorm_type="WithBias", **_):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.embed = nn.Conv2d(3, dim, 3, 1, 1, bias=bias)
        self.encoder_level1 = _stage(dim, num_blocks[0], mix_kernel_size[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _stage(dim * 2, num_blocks[1], mix_kernel_size[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _stage(dim * 4, num_blocks[2], mix_kernel_size[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _stage(dim * 8, num_blocks[3], mix_kernel_size[3], *a)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def encode(self, inp):
        e1 = self.encoder_level1(self.embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    @staticmethod
    def _padin(x, m):
        h, w = x.shape[-2:]
        ph, pw = -h % m, -w % m
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x):
        return self.encode(self._padin(x, self.mult))
