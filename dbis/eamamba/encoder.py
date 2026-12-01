"""The encoder of EAMamba: patch_embed, the three encoder levels with their downsamplings and the latent blocks.
The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.block import Downsample, create_blocks
from .blocks.scan import ScanTransform

MAMBA_CFG = {"scan_type": "diagonal", "scan_count": 8, "scan_merge_method": "concate", "disable_z_branch": False,
             "d_state": 16, "d_conv": 3, "expand": 1, "conv_2d": True}


class EAMambaEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (dim), 1/2, 1/4, 1/8 (8 dim, latent)] for the input replicate-padded to
    a multiple of 8."""
    mult = 8

    def __init__(self, dim=64, num_blocks=(4, 6, 6, 7), ffn_expansion_factor=2.0, bias=False,
                 layernorm_type="WithBias", channel_mixer_type="simple", mamba_cfg=None, **_):
        super().__init__()
        cfg = dict(MAMBA_CFG if mamba_cfg is None else mamba_cfg)
        st = (cfg.pop("scan_type") or "").lower() or None
        self.scan_transform = ScanTransform(st, cfg.pop("scan_count"), cfg.pop("scan_merge_method"))
        self.shared = dict(ffn_expansion_factor=ffn_expansion_factor, bias=bias, layernorm_type=layernorm_type,
                           scan_transform=self.scan_transform, mamba_cfg=cfg,
                           channel_mixer_type=channel_mixer_type.lower())
        s = self.shared
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, 3, padding=1, bias=False)
        self.encoder_level1 = create_blocks(num_blocks[0], dim, **s)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = create_blocks(num_blocks[1], dim * 2, **s)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = create_blocks(num_blocks[2], dim * 4, **s)
        self.down3_4 = Downsample(dim * 4)
        self.latent = create_blocks(num_blocks[3], dim * 8, **s)
        self.feature_info = [{"num_chs": dim, "reduction": 1, "module": "encoder_level1"},
                             {"num_chs": dim * 2, "reduction": 2, "module": "encoder_level2"},
                             {"num_chs": dim * 4, "reduction": 4, "module": "encoder_level3"},
                             {"num_chs": dim * 8, "reduction": 8, "module": "latent"}]

    def pad(self, x):
        h, w = x.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

    def encode(self, x):
        e1 = self.encoder_level1(self.patch_embed.proj(x))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        return [e1, e2, e3, self.latent(self.down3_4(e3))]

    def forward(self, x):
        return self.encode(self.pad(x))
