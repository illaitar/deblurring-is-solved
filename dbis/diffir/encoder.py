"""The encoder of DiffIR-S2: the prior branch (CPEN condition + 4 DDPM steps -> IPR) and the encoder half of the
DIRformer (patch embedding, encoder levels 1-3, latent). The full network (net.py) subclasses it, so the weights keep
the authors' names (G.*, condition.*, denoise.*)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.prior import CPEN, denoise, posterior_coefs
from .blocks.transformer import Downsample, OverlapPatchEmbed, TransformerBlock, run


def _level(dim, n, heads, ffn, bias, ln):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias, ln) for _ in range(n)])


class DIRformerEncoder(nn.Module):
    def __init__(self, inp_channels=3, dim=48, num_blocks=(3, 5, 6, 6), heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias"):
        super().__init__()
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = _level(dim, num_blocks[0], heads[0], *a)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _level(dim * 2, num_blocks[1], heads[1], *a)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _level(dim * 4, num_blocks[2], heads[2], *a)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _level(dim * 8, num_blocks[3], heads[3], *a)

    def encode(self, x, k_v):
        e1 = run(self.encoder_level1, self.patch_embed(x), k_v)
        e2 = run(self.encoder_level2, self.down1_2(e1), k_v)
        e3 = run(self.encoder_level3, self.down2_3(e2), k_v)
        return [e1, e2, e3, run(self.latent, self.down3_4(e3), k_v)]


class DiffIRS2Encoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (48 ch), 1/2 (96), 1/4 (192), 1/8 (384, the latent)] for the input
    replicate-padded to a multiple of 8. The IPR comes from a Gaussian start vector drawn with a generator seeded
    `seed` for every frame (the benchmark adapter: torch.manual_seed(0) before each frame)."""

    def __init__(self, n_encoder_res=5, inp_channels=3, dim=48, num_blocks=(3, 5, 6, 6), heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias", n_denoise_res=1,
                 linear_start=0.1, linear_end=0.99, timesteps=4, seed=0, **_):
        super().__init__()
        self.G = DIRformerEncoder(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        self.condition = CPEN(n_feats=64, n_encoder_res=n_encoder_res)
        self.denoise = denoise(n_feats=64, n_denoise_res=n_denoise_res, timesteps=timesteps)
        self.timesteps, self.seed, self.mult = timesteps, seed, 8
        self.coef1, self.coef2 = posterior_coefs(timesteps, linear_start, linear_end)
        self.feature_info = [{"num_chs": dim * 2 ** i, "reduction": 2 ** i,
                              "module": f"G.{n}"} for i, n in
                             enumerate(("encoder_level1", "encoder_level2", "encoder_level3", "latent"))]

    def prior(self, img, noise=None):
        """IPR [B, 256] (ldm/ddpm.py DDPM.forward, eval branch). noise: the start vector; default one draw of
        torch.randn((1, 256)) per frame from a generator seeded self.seed."""
        b = img.shape[0]
        if noise is None:
            g = torch.Generator(device=img.device)
            noise = torch.cat([torch.randn((1, 256), generator=g.manual_seed(self.seed), device=img.device)
                               for _ in range(b)])
        c = self.condition(img)
        ipr = noise
        for i in reversed(range(self.timesteps)):
            t = torch.full((b,), i, device=img.device, dtype=torch.long)
            x0 = self.denoise(ipr, t, c)
            k1, k2 = (torch.full((b, 1), k[i], dtype=torch.float32, device=img.device) for k in (self.coef1, self.coef2))
            ipr = k1 * x0 + k2 * ipr            # float32 coefficients, as the authors' buffers (matters under autocast)
        return ipr

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")

    def forward(self, x):
        x = self.pad(x)
        return self.G.encode(x, self.prior(x))
