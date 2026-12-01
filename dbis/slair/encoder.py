"""The encoder of SLAIR: the VA-VAE encoder (encoder.*) and quant_conv. The full network (net.py, SLAIR) subclasses it,
so its weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.vae import Encoder

CH, CH_MULT, Z = 128, (1, 1, 2, 2, 4), 32


class SLAIREncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> the output of each VAE level (1, 1/2, 1/4, 1/8, 1/16 of the frame, for the
    input replicate-padded to a multiple of 16), then the latent moments (mean and log-variance, 64 channels, 1/16)."""
    mult = 16

    def __init__(self, **_):
        super().__init__()
        self.encoder = Encoder(ch=CH, ch_mult=CH_MULT, num_res_blocks=2, attn_resolutions=(16,), in_channels=3,
                               resolution=256, z_channels=Z, double_z=True)
        self.quant_conv = nn.Conv2d(2 * Z, 2 * Z, 1)
        self.feature_info = [{"num_chs": CH * m, "reduction": 2 ** i, "module": f"encoder.down.{i}"}
                             for i, m in enumerate(CH_MULT)] + [{"num_chs": 2 * Z, "reduction": 16, "module": "quant_conv"}]

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")

    def encode(self, xp):
        """xp in [0, 1], already padded -> (moments, level outputs)."""
        h, feats = self.encoder(xp * 2.0 - 1.0)
        return self.quant_conv(h), feats

    def forward(self, x):
        moments, feats = self.encode(self.pad(x))
        return feats + [moments]
