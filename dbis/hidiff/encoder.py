"""The encoder of HI-Diff: the diffusion prior (latent encoder le_dm + denoiser `denoise`, sampled from a fixed seed),
its multi-scale versions (down_1, down_2), the patch embedding, encoder levels 1-3 and the latent level. The full
network (net.py, HIDiff) subclasses it, so the weights keep these names."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.prior import Denoising, LatentEncoder, SimpleDenoise
from .blocks.transformer import BasicLayer, Downsample, OverlapPatchEmbed, TokenMix


def _schedule(ldm, timesteps, linear_start, linear_end):
    """Float64 coefficients (python lists) of the authors' two samplers.
    ldm False: hi_diff/utils/beta_schedule.py 'linear' (np.linspace of the betas), eps prediction, HI_Diff_S2 local sampler.
    ldm True: ldm/util2.py 'linear' (linspace of sqrt betas, squared), x0 prediction, ldm/ddpm.py DDPM eval branch."""
    if ldm:
        betas = np.linspace(linear_start ** 0.5, linear_end ** 0.5, timesteps, dtype=np.float64) ** 2
    else:
        betas = np.linspace(float(linear_start), float(linear_end), timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    ac = np.cumprod(alphas, axis=0)
    acp = np.append(1.0, ac[:-1])
    return {"s_recip": np.sqrt(1.0 / ac).tolist(), "s_recipm1": np.sqrt(1.0 / ac - 1).tolist(),
            "coef1": (betas * np.sqrt(acp) / (1.0 - ac)).tolist(),
            "coef2": ((1.0 - acp) * np.sqrt(alphas) / (1.0 - ac)).tolist()}


class HIDiffEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [level 1 (dim ch, 1/1), level 2 (2 dim, 1/2), level 3 (4 dim, 1/4),
    latent (8 dim, 1/8)] for the input replicate-padded to a multiple of 8, conditioned on the sampled prior."""

    def __init__(self, inp_channels=3, dim=48, num_blocks=(3, 5, 6, 6), heads=(1, 2, 4, 8), ffn_expansion_factor=2.66,
                 bias=False, LayerNorm_type="WithBias", embed_dim=64, group=4, ldm=False, le_blocks=6, d_inner=512,
                 d_blocks=4, n_denoise_res=4, timesteps=8, linear_start=0.1, linear_end=0.99, seed=100, **_):
        super().__init__()
        self.group, self.embed_dim, self.ldm, self.seed, self.timesteps = group, embed_dim, ldm, seed, timesteps
        self.coefs = _schedule(ldm, timesteps, linear_start, linear_end)
        self.le_dm = LatentEncoder(inp_channels, embed_dim, le_blocks, group, 0.5, 4, act="lrelu" if ldm else "gelu")
        if ldm:
            self.denoise = SimpleDenoise(embed_dim, n_denoise_res)
        else:
            self.denoise = Denoising(embed_dim * 4, embed_dim * 4, d_inner, d_blocks, group=group, patch_expansion=0.5,
                                     channel_expansion=2)
        g2 = group * group
        self.down_1 = TokenMix(g2, g2 // 4, embed_dim * 4)
        self.down_2 = TokenMix(g2 // 4, 1, embed_dim * 4)
        L = dict(ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, embed_dim=embed_dim)
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = BasicLayer(dim, heads[0], num_blocks=num_blocks[0], group=group, **L)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = BasicLayer(dim * 2, heads[1], num_blocks=num_blocks[1], group=group // 2, **L)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = BasicLayer(dim * 4, heads[2], num_blocks=num_blocks[2], group=group // 2, **L)
        self.down3_4 = Downsample(dim * 4)
        self.latent = BasicLayer(dim * 8, heads[3], num_blocks=num_blocks[3], group=1, **L)
        self.feature_info = [{"num_chs": dim * m, "reduction": r, "module": n} for m, r, n in
                             ((1, 1, "encoder_level1"), (2, 2, "encoder_level2"), (4, 4, "encoder_level3"),
                              (8, 8, "latent"))]
        self.mult = 8

    # ---------------------------------------------------------------- the prior
    def start_noise(self, b, dtype, device):
        """N(0, I) start of the prior tokens: one generator seeded `seed` per frame (the benchmark adapter)."""
        out = []
        for _ in range(b):
            g = torch.Generator(device=device)
            g.manual_seed(self.seed)
            out.append(torch.randn((1, self.group * self.group, self.embed_dim * 4), generator=g, dtype=dtype,
                                   device=device))
        return torch.cat(out)

    def prior(self, img, noise=None):
        c = self.le_dm(img)
        b, n = c.shape[:2]
        dev = img.device
        k = {name: torch.tensor(v, dtype=torch.float32, device=dev) for name, v in self.coefs.items()}
        if self.ldm:                                     # ldm/ddpm.py eval: randn float32, x0 prediction, posterior mean
            x = self.start_noise(b, torch.float32, dev) if noise is None else noise
            for i in reversed(range(self.timesteps)):
                t = torch.full((b,), i, device=dev, dtype=torch.long)
                x0 = self.denoise(x, c, torch.full((b, n), i, device=dev, dtype=torch.long))
                c1 = k["coef1"].gather(-1, t).reshape(b, 1, 1)
                c2 = k["coef2"].gather(-1, t).reshape(b, 1, 1)
                x = c1 * x0 + c2 * x
            return x
        x = self.start_noise(b, c.dtype, dev) if noise is None else noise   # randn_like(prior_c)
        for i in reversed(range(self.timesteps)):
            eps = self.denoise(x, c, torch.full(x.shape, i + 1, device=dev, dtype=torch.long))
            x0 = (k["s_recip"][i] * x - k["s_recipm1"][i] * eps).clamp_(-1.0, 1.0)
            x = k["coef1"][i] * x0 + k["coef2"][i] * x
        return x

    def priors(self, p1):
        p2 = self.down_1(p1)
        return p1, p2, self.down_2(p2).flatten(1)

    def encode(self, inp, p1, p2, p3):
        """inp padded to a multiple of 8."""
        e1 = self.encoder_level1(self.patch_embed(inp), p1)
        e2 = self.encoder_level2(self.down1_2(e1), p2)
        e3 = self.encoder_level3(self.down2_3(e2), p2)
        return [e1, e2, e3, self.latent(self.down3_4(e3), p3)]

    def _pad8(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x

    def forward(self, x, noise=None):
        x = self._pad8(x)
        return self.encode(x, *self.priors(self.prior(x, noise)))
