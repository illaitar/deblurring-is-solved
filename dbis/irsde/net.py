"""The full IR-SDE network: IRSDE (the score U-Net of encoder.py plus its middle and up path, and the reverse-SDE
sampler; restore() of dbis/restore.py) and fold() (the authors' checkpoint -> our state dict). See dbis/irsde/__init__.py.
fast=True is dbisf-IR-SDE (blocks/fast.py): the same weights, sampler and random numbers, float16 convolutions with the
precision-sensitive parts in float32, t tables, one compiled function per reverse-SDE step."""
import math

import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as FST
from .blocks.attention import attn_block
from .blocks.resblock import ResBlock, default_conv
from .blocks.sde import irsde_schedule
from .encoder import IRSDEEncoder


class IRSDE(Restorer, IRSDEEncoder):
    """IR-SDE (deblurring release): ConditionalUNet nf 64, depth 4 as the score network, IRSDE max_sigma 10, T 100,
    cosine schedule, eps 0.005 (options/test/ir-sde.yml). forward(x [B, 3, H, W] in [0, 1]) samples each image as the
    benchmark does: torch.manual_seed(seed) in a forked RNG (the caller's RNG state is untouched), xt = x + N(0,
    (10/255)^2), then T reverse-SDE Euler-Maruyama steps with fresh N(0, 1) noise each step (test.py, reverse_sde).
    Every image of a batch is sampled on its own with the same seed, so the output does not depend on the batch.
    score(xt, cond, t) is the authors' ConditionalUNet.forward (reflect pad to 16 inside, cropped back).

    fast=True (dbisf): fast_dtype "fp16" | "bf16" | "fp32" for the convolutions (LayerNorm, attention and the SDE
    update stay float32), channels_last, fast_compile a torch.compile mode for the per-step function (None = eager);
    restore(compile=...) overrides it. The fast path manages its own precision: restore()'s precision stays "fp32"."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, in_nc=3, out_nc=3, nf=64, depth=4, max_sigma=10, T=100, eps=0.005, seed=0, fast=False,
                 fast_dtype="fp16", channels_last=True, fast_compile="default"):
        super().__init__(in_nc, nf, depth)
        time_dim = nf * 4
        self.ups = nn.ModuleList()
        for i in range(depth):
            dim_in, dim_out = nf * 2 ** i, nf * 2 ** (i + 1)
            self.ups.insert(0, nn.ModuleList([
                ResBlock(dim_out + dim_in, dim_out, time_dim),
                ResBlock(dim_out + dim_in, dim_out, time_dim),
                attn_block(dim_out),
                nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(dim_out, dim_in, 3, 1, 1))
                if i != 0 else default_conv(dim_out, dim_in)]))
        mid = nf * 2 ** depth
        self.mid_block1 = ResBlock(mid, mid, time_dim)
        self.mid_attn = attn_block(mid)
        self.mid_block2 = ResBlock(mid, mid, time_dim)
        self.final_res_block = ResBlock(nf * 2, nf, time_dim)
        self.final_conv = nn.Conv2d(nf, out_nc, 3, 1, 1)
        self.T, self.seed = T, seed
        with torch.device("cpu"):                    # plain CPU tensors also when the net is built on meta
            self.sde = irsde_schedule(max_sigma, T, eps)
        self.fast, self.fast_dtype, self.channels_last, self.fast_compile = fast, fast_dtype, channels_last, fast_compile

    def score(self, xt, cond, time):
        """The predicted noise of the authors' ConditionalUNet (named score for the U-Net call; IRSDE.score_fn turns
        it into the score as -noise / sigma_bar)."""
        h, w = xt.shape[2:]
        skips, x, x_, t = self.encode(xt, cond, time)
        x = self.mid_block2(self.mid_attn(self.mid_block1(x, t)), t)
        for b1, b2, attn, up in self.ups:
            x = b1(torch.cat([x, skips.pop()], dim=1), t)
            x = attn(b2(torch.cat([x, skips.pop()], dim=1), t))
            x = up(x)
        x = self.final_res_block(torch.cat([x, x_], dim=1), t)
        return self.final_conv(x)[..., :h, :w]

    def sample(self, mu):
        """One reverse SDE from mu (the blurred image) as sde_utils.IRSDE: noise_state, then reverse_sde_step for
        t = T..1 (score from the U-Net, drift, then dispersion noise)."""
        s, dev = self.sde, mu.device
        thetas, sigmas, sbars = (s[k].to(dev) for k in ("thetas", "sigmas", "sigma_bars"))
        dt = s["dt"]
        sq = math.sqrt(dt)
        x = mu + torch.randn_like(mu) * s["max_sigma"]
        for t in reversed(range(1, self.T + 1)):
            score = -self.score(x, mu, t) / sbars[t]
            drift = (thetas[t] * (mu - x) - sigmas[t] ** 2 * score) * dt
            x = x - drift - sigmas[t] * (torch.randn_like(x) * sq)
        return x

    # ---------------------------------------------------------------- dbisf (fast=True)
    def fast_setup(self):
        if not getattr(self, "_fready", False):
            FST.setup(self, self.fast_dtype, self.channels_last)

    def _fast_step(self, x, mu, mup, z, ti):
        with torch.autocast("cuda", enabled=False):
            return FST.step(self, x, mu, mup, z, ti)

    def fast_stepfn(self, mode=None):
        """The per-step function: compiled with mode (default self.fast_compile; None or "0" = eager), cached."""
        mode = self.fast_compile if mode is None else mode
        if mode in (None, False, "0", "eager"):
            return self._fast_step
        cache = self.__dict__.setdefault("_fcomp", {})
        if mode not in cache:
            cache[mode] = torch.compile(self._fast_step, mode=mode)
        object.__setattr__(self, "_fgraphs", mode in ("reduce-overhead", "max-autotune"))
        return cache[mode]

    def fast_sample(self, mu, mode=None):
        self.fast_setup()
        return FST.sample(self, mu.float(), self.fast_stepfn(mode))

    def _compile(self, mode):
        if self.fast:
            object.__setattr__(self, "fast_compile", mode)
        else:
            super()._compile(mode)

    def forward(self, x):
        outs = []
        for i in range(x.shape[0]):
            if self.fast:
                outs.append(self.fast_sample(x[i:i + 1]))
                continue
            devs = [x.device.index if x.device.index is not None else torch.cuda.current_device()] \
                if x.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devs):
                torch.manual_seed(self.seed)
                outs.append(self.sample(x[i:i + 1]))
        return torch.cat(outs)

    def train_forward(self, xt, cond, t):
        """Training (dbis/train.py): the noise prediction of the score U-Net (the authors train it with an L1 loss
        on the optimum reverse step; see their models/denoising_model.py)."""
        return self.score(xt, cond, t)


def fold(sd):
    """The authors' state dict (ir-sde-deblurring.pth, a plain state dict of ConditionalUNet) -> ours: the same names."""
    return {k[len("module."):] if k.startswith("module.") else k: v.float().contiguous() for k, v in sd.items()}
