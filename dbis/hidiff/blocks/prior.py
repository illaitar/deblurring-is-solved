"""The prior side of HI-Diff (hi_diff/archs/latent_encoder_arch.py, denoising_arch.py, denoising_simple_arch.py): the
latent encoder of the blurred frame (the condition c, group x group tokens of 4 embed_dim channels) and the two
denoisers of the prior tokens (GoPro release: token-mixing MLP; RealBlur releases: plain residual-free MLP stack).
Weight names as the authors'."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, num_patches, embed_dims, patch_expansion, channel_expansion):
        super().__init__()
        pm, cm = int(patch_expansion * num_patches), int(channel_expansion * embed_dims)
        self.patch_mixer = nn.Sequential(nn.Linear(num_patches, pm), nn.GELU(), nn.Linear(pm, num_patches))
        self.channel_mixer = nn.Sequential(nn.Linear(embed_dims, cm), nn.GELU(), nn.Linear(cm, embed_dims))
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)

    def forward(self, x):
        x = x + self.patch_mixer(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mixer(self.norm2(x))


class LatentEncoder(nn.Module):
    """latent_encoder_gelu (act="gelu") or latent_encoder_lrelu (act="lrelu"): [B, 3, H, W] -> [B, group**2, 4 embed_dim]."""
    def __init__(self, in_chans=3, embed_dim=64, block_num=6, group=4, patch_expansion=0.5, channel_expansion=4,
                 act="gelu"):
        super().__init__()
        A = (lambda: nn.GELU()) if act == "gelu" else (lambda: nn.LeakyReLU(0.1, True))
        self.pixel_unshuffle = nn.PixelUnshuffle(4)
        self.conv1 = nn.Sequential(nn.Conv2d(in_chans * 16, embed_dim, 3, 1, 1), A())
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 3, 1, 1), A(),
                                                   nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)) for _ in range(block_num)])
        if act == "gelu":
            self.conv2 = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
            c = embed_dim
        else:
            self.conv2 = nn.Sequential(nn.Conv2d(embed_dim, embed_dim * 2, 3, padding=1), A(),
                                       nn.Conv2d(embed_dim * 2, embed_dim * 2, 3, padding=1), A(),
                                       nn.Conv2d(embed_dim * 2, embed_dim * 4, 3, padding=1), A())
            c = embed_dim * 4
        self.pool = nn.AdaptiveAvgPool2d((group, group))
        self.mlp = MLP(group * group, c, patch_expansion, channel_expansion)
        self.end = nn.Sequential(nn.Linear(c, embed_dim * 4), A())

    def forward(self, x):
        x = self.conv1(self.pixel_unshuffle(x))
        for block in self.blocks:
            x = block(x) + x
        x = self.pool(self.conv2(x))
        x = x.flatten(2).transpose(1, 2)
        return self.end(self.mlp(x))


class Denoising(nn.Module):
    """denoising (GoPro release): predicts the noise of the prior tokens from (x_t, t, c)."""
    def __init__(self, in_channel=256, out_channel=256, inner_channel=512, block_num=4, layerscale_value=1e-3, group=4,
                 patch_expansion=0.5, channel_expansion=2):
        super().__init__()
        self.time_mlp = nn.Parameter(layerscale_value * torch.ones(1))
        self.first_layer = nn.Sequential(nn.Linear(in_channel * 3, inner_channel), nn.LeakyReLU(0.2, True))
        self.blocks = nn.ModuleList([nn.Sequential(MLP(group * group, inner_channel, patch_expansion, channel_expansion),
                                                   nn.GELU()) for _ in range(block_num - 2)])
        self.final_layer = nn.Sequential(nn.Linear(inner_channel, out_channel), nn.GELU())

    def forward(self, x, c, time):
        x = self.first_layer(torch.cat([x, time * self.time_mlp, c], dim=-1))
        for block in self.blocks:
            x = block(x)
        return self.final_layer(x)


class ResMLP(nn.Module):
    def __init__(self, n_feats=512):
        super().__init__()
        self.resmlp = nn.Sequential(nn.Linear(n_feats, n_feats), nn.LeakyReLU(0.1, True))

    def forward(self, x):
        return self.resmlp(x)


class SimpleDenoise(nn.Module):
    """simple_denoise (RealBlur releases): predicts x0 of the prior tokens from (c, t / max_period, x_t)."""
    def __init__(self, n_feats=64, n_denoise_res=4, timesteps=5):
        super().__init__()
        self.max_period = timesteps * 10
        c = 4 * n_feats
        self.resmlp = nn.Sequential(nn.Linear(c * 2 + 1, c), nn.LeakyReLU(0.1, True),
                                    *[ResMLP(c) for _ in range(n_denoise_res)])

    def forward(self, x, c, t):
        b, n, _ = x.shape
        t = (t.float() / self.max_period).view(b, n, 1)
        return self.resmlp(torch.cat([c, t, x], dim=-1))
