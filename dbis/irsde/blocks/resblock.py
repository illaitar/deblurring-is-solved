"""ResBlock of the IR-SDE score U-Net (codes/config/deblurring/models/modules/module_util.py): two 3x3 convs (no
bias) with SiLU, the first modulated by scale and shift from the time embedding, and a 1x1 residual conv when the width
changes. Weight names as the authors': mlp.1, block1.proj, block2.proj, res_conv."""
import torch.nn as nn


def default_conv(dim_in, dim_out, kernel_size=3, bias=False):
    return nn.Conv2d(dim_in, dim_out, kernel_size, padding=kernel_size // 2, bias=bias)


class Block(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = default_conv(dim_in, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.act(x)


class ResBlock(nn.Module):
    def __init__(self, dim_in, dim_out, time_emb_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
        self.block1 = Block(dim_in, dim_out)
        self.block2 = Block(dim_out, dim_out)
        self.res_conv = default_conv(dim_in, dim_out, 1) if dim_in != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        e = self.mlp(time_emb)[:, :, None, None]
        h = self.block1(x, scale_shift=e.chunk(2, dim=1))
        h = self.block2(h)
        return h + self.res_conv(x)
