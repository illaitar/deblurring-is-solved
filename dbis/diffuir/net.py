"""The full network of DiffUIR: DiffUIR (the residual-diffusion U-Net of encoder.py + its decoder, with the authors'
3-step DDIM sampler in forward(); restore() of dbis/restore.py) and fold() (the authors' checkpoint -> our state dict).
See dbis/diffuir/__init__.py."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.attention import Attention, LinearAttention, PreNorm, Residual
from .blocks.resnet import ResnetBlock, Upsample
from .encoder import DiffUIREncoder, schedule


class DiffUIR(Restorer, DiffUIREncoder):
    """DiffUIR-L by default (dim 64, mults 1-2-4-8, 36.26 M parameters), objective pred_res, condition on the blurry
    frame. forward(x): [B, 3, H, W] in [0, 1] -> [B, 3, H, W]: replicate-pad to a multiple of 16 (the benchmark
    adapter), start from (1 - delta_cumsum[T-1]) (2x - 1) + sqrt(sum_scale) * noise with the noise drawn from a
    generator seeded with `seed` on every call (the benchmark seeds 10 before every frame), then `steps` DDIM steps
    (eta 0) and the last state (the predicted x0, clamped to [-1, 1]) mapped back to [0, 1].
    With batch > 1 the noise of a batch is one draw, so frames get other noise than one by one (restore default 1)."""
    kind = "image"
    train_checkpoint = ("ResnetBlock",)

    def __init__(self, dim=64, dim_mults=(1, 2, 4, 8), channels=3, groups=8, timesteps=1000, delta_end=1.8e-3,
                 steps=3, sum_scale=0.01, seed=10, pad=16):
        super().__init__(dim, dim_mults, channels, groups, timesteps, delta_end)
        self.steps, self.sum_scale, self.seed, self.mult = steps, sum_scale, seed, pad
        tdim = dim * 4
        mid = dim * dim_mults[-1]
        self.mid_block1 = ResnetBlock(mid, mid, tdim, groups)
        self.mid_attn = Residual(PreNorm(mid, Attention(mid)))
        self.mid_block2 = ResnetBlock(mid, mid, tdim, groups)
        self.ups = nn.ModuleList()
        for i, (a, b) in enumerate(reversed(self.in_out)):
            last = i == len(self.in_out) - 1
            self.ups.append(nn.ModuleList([
                ResnetBlock(b + a, b, tdim, groups), ResnetBlock(b + a, b, tdim, groups),
                Residual(PreNorm(b, LinearAttention(b))),
                Upsample(b, a) if not last else nn.Conv2d(b, a, 3, padding=1)]))
        self.final_res_block = ResnetBlock(dim * 2, dim, tdim, groups)
        self.final_conv = nn.Conv2d(dim, channels, 1)

    def unet(self, x, time):
        """The authors' Unet.forward: x [B, 6, H, W] (state, condition), time [B] -> predicted residual."""
        H, W = x.shape[2:]
        r, t, h, x = self.encode(self.pad(x), time)
        x = self.mid_block2(self.mid_attn(self.mid_block1(x, t)), t)
        for b1, b2, attn, up in self.ups:
            x = b1(torch.cat((x, h.pop()), dim=1), t)
            x = attn(b2(torch.cat((x, h.pop()), dim=1), t))
            x = up(x)
        x = self.final_conv(self.final_res_block(torch.cat((x, r), dim=1), t))
        return x[..., :H, :W].contiguous()

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        ac, dc = (a.to(x.device) for a in schedule(self.timesteps, self.delta_end))
        T = self.timesteps
        times = list(reversed(torch.linspace(-1, T - 1, steps=self.steps + 1).int().tolist()))
        g = torch.Generator(device=x.device)
        g.manual_seed(self.seed)
        xin = 2 * x - 1
        img = (1 - dc[-1]) * xin + math.sqrt(self.sum_scale) * torch.randn(x.shape, generator=g, device=x.device,
                                                                            dtype=x.dtype)
        for t, tn in zip(times[:-1], times[1:]):
            tc = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            pred_res = self.unet(torch.cat((img, xin), dim=1), ac[tc] * T).clamp(-1, 1)
            if tn < 0:
                img = (xin - pred_res).clamp(-1, 1)
                continue
            img = img - (ac[t] - ac[tn]) * pred_res + (dc[t] - dc[tn]) * xin
        return ((img + 1) * 0.5)[..., :h, :w]


def fold(sd):
    """The authors' EMA state dict (key "ema" of model-300.pt) -> the state dict of DiffUIR: the U-Net weights of the
    EMA model (prefix ema_model.model.unet0.); the diffusion tables are recomputed, the online model is dropped."""
    p = "ema_model.model.unet0."
    return {k[len(p):]: v.float().contiguous() for k, v in sd.items() if k.startswith(p)}
