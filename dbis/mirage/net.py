"""The full network of MIRAGE (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the authors'
Lightning checkpoint -> our state dict). See dbis/mirage/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import Upsample, stage
from .encoder import MIRAGEEncoder

SPD_HEAD = ("reduce_shallow.", "reduce_latent.", "spd_proj_shallow.", "spd_proj_latent.")


class MIRAGE(Restorer, MIRAGEEncoder):
    """Restormer-like U-Net of MIRAGE blocks. Defaults: MIRAGE-S (dim 30, refinement 3); MIRAGE-T is dim 24,
    refinement 2. forward(x [B, 3, H, W] in [0, 1]) replicate-pads to a multiple of 16 (the benchmark adapter's
    padding; the authors' test script feeds 16-aligned crops) and crops back. The SPD contrastive head of the authors
    is a training loss only and is not built (fold drops its weights). Preset: whole frame, fp16 autocast (the
    leaderboard runs' precision)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, dim=30, num_blocks=(3, 5, 5, 7), num_refinement_blocks=3, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias", precision="fp16"):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.precision = precision
        self.up4_3 = Upsample(dim * 4)
        self.reduce_chan_level3 = nn.Conv2d(dim * 2 + dim * 4, dim * 4, kernel_size=1, bias=bias)
        self.reduce_dim_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = stage(num_blocks[2], dim * 4, heads[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = stage(num_blocks[1], dim * 2, heads[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = stage(num_blocks[0], dim * 2, heads[0], *a)
        self.refinement = stage(num_refinement_blocks, dim * 2, heads[0], *a)
        self.output = nn.Conv2d(dim * 2, 3, kernel_size=3, padding=1, bias=bias)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, x):
        h, w = x.shape[-2:]
        inp = self.pad(x, self.mult)
        e1, e2, e3, lat = self.encode(inp)
        lat = self.reduce_dim_level3(lat)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return (self.output(self.refinement(d1)) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (a Lightning .ckpt dict, its "state_dict", or the bare network state dict) -> ours:
    the "net." prefix stripped, other LightningModule keys and the SPD loss head dropped, nothing else changed."""
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if any(k.startswith("net.") for k in sd):
        sd = {k[4:]: v for k, v in sd.items() if k.startswith("net.")}
    return {k: (v.float() if v.is_floating_point() else v).contiguous() for k, v in sd.items()
            if not k.startswith(SPD_HEAD)}
