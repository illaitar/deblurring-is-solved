"""The encoder of DiffUIR's U-Net: init conv, time MLP and the four down stages. The full network (net.py, DiffUIR)
subclasses it, so its modules keep the authors' names (init_conv, time_mlp, downs) in the weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.attention import LinearAttention, PreNorm, Residual
from .blocks.resnet import Downsample, ResnetBlock, SinusoidalPosEmb


def schedule(timesteps=1000, delta_end=1.8e-3):
    """The authors' coefficient tables (ResidualDiffusion.init()), float32 on the CPU: alphas_cumsum, delta_cumsum."""
    betas = torch.linspace(0.0001, 0.02, timesteps, dtype=torch.float32)
    alphas_cumsum = 1 - torch.cumprod(1.0 - betas, dim=0) ** 0.5
    delta_cumsum = torch.linspace(1e-6, delta_end, timesteps, dtype=torch.float32).cumsum(dim=0).clip(0, 1)
    return alphas_cumsum, delta_cumsum


class DiffUIREncoder(nn.Module):
    """forward(x) -> the skip features of the U-Net at 1, 1/2, 1/4, 1/8 (after each stage's attention) and the 1/8 map
    before the bottleneck. x: [B, 3, H, W] in [0, 1] (the network input of the first sampling step is formed without
    its noise: (1 - delta_cumsum[-1]) (2x - 1) next to 2x - 1, time of step T - 1), or the 6-channel network input
    itself with forward(x, t). H, W are reflect-padded to a multiple of 8 as the authors' Unet does."""

    def __init__(self, dim=64, dim_mults=(1, 2, 4, 8), channels=3, groups=8, timesteps=1000, delta_end=1.8e-3, **_):
        super().__init__()
        self.timesteps, self.delta_end = timesteps, delta_end
        self.depth = len(dim_mults)
        self.init_conv = nn.Conv2d(channels * 2, dim, 7, padding=3)
        dims = [dim, *[dim * m for m in dim_mults]]
        self.in_out = list(zip(dims[:-1], dims[1:]))
        tdim = dim * 4
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(dim), nn.Linear(dim, tdim), nn.GELU(), nn.Linear(tdim, tdim))
        self.downs = nn.ModuleList()
        info = []
        for i, (a, b) in enumerate(self.in_out):
            last = i == len(self.in_out) - 1
            self.downs.append(nn.ModuleList([
                ResnetBlock(a, a, tdim, groups), ResnetBlock(a, a, tdim, groups),
                Residual(PreNorm(a, LinearAttention(a))),
                Downsample(a, b) if not last else nn.Conv2d(a, b, 3, padding=1)]))
            info.append({"num_chs": a, "reduction": 2 ** i, "module": f"downs.{i}"})
        info.append({"num_chs": dims[-1], "reduction": 2 ** (len(self.in_out) - 1), "module": f"downs.{len(self.in_out) - 1}.3"})
        self.feature_info = info

    def pad(self, x):
        s = 2 ** self.depth
        h, w = x.shape[-2:]
        return F.pad(x, (0, (s - w % s) % s, 0, (s - h % s) % s), "reflect")

    def encode(self, x, time):
        """x: the padded 6-channel input; time: [B] float. -> (r, t, skips, x)"""
        x = self.init_conv(x)
        r = x.clone()
        t = self.time_mlp(time)
        h = []
        for b1, b2, attn, down in self.downs:
            x = b1(x, t)
            h.append(x)
            x = attn(b2(x, t))
            h.append(x)
            x = down(x)
        return r, t, h, x

    def forward(self, x, time=None):
        if x.shape[1] == 3:
            ac, dc = schedule(self.timesteps, self.delta_end)
            u = 2 * x - 1
            x = torch.cat(((1 - dc[-1].to(x.device)) * u, u), dim=1)
            time = (ac[-1] * self.timesteps).to(x.device).expand(x.shape[0])
        _, _, h, y = self.encode(self.pad(x), time)
        return h[1::2] + [y]
