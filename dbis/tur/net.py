"""The full TransWeather network as retrained with TUR: TURTransWeather (encoder of encoder.py, the task-query
decoder Tdec, the conv tail and the tanh head; restore() of dbis/restore.py) and fold() (checkpoint -> state dict).
See dbis/tur/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.convtail import ConvLayer, convprojection
from .blocks.transformer import Block_dec, OverlapPatchEmbed, layer_norm
from .encoder import TURTransWeatherEncoder


class Tdec(nn.Module):
    """The decoder of TransWeather: one stride-2 patch embedding of the 1/32 features, three blocks whose queries are
    48 learned task queries."""

    def __init__(self, dim=512, heads=8, mlp=4, depth=3):
        super().__init__()
        self.patch_embed1 = OverlapPatchEmbed(3, 2, dim, dim)
        self.block1 = nn.ModuleList([Block_dec(dim, heads, mlp, 1) for _ in range(depth)])
        self.norm1 = layer_norm(dim)

    def forward(self, x):
        x, h, w = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, h, w)
        return self.norm1(x).reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()


class TURTransWeather(Restorer, TURTransWeatherEncoder):
    """TransWeather (Valanarasu et al., CVPR 2022) with the weights of TUR (Wu et al., AAAI 2025, Transweather_TUR_5task).
    forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W]: replicate-padded to a multiple of 16 and cropped back, as the
    benchmark runs it; the output is the authors' tanh (not clamped). Defaults of restore: whole frame, batch 1, fp16
    autocast (the benchmark's quality precision for this method)."""
    kind = "image"
    train_checkpoint = ("Block", "Block_dec")

    def __init__(self, precision="fp16"):
        super().__init__()
        self.precision = precision
        self.Tdec = Tdec()
        self.convtail = convprojection()
        self.clean = ConvLayer(8, 3, 3, 1, 1)
        self.active = nn.Tanh()

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, x):
        h, w = x.shape[-2:]
        x1 = self.Tenc(self.pad(x))
        x = self.convtail(x1, self.Tdec(x1[3]))
        return self.active(self.clean(x))[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """Checkpoint (key "params" of Transweather_TUR_*.pth) -> our state dict: TUR's training-only uncertainty head
    var_conv.* is dropped (it is not on the output path); everything else is kept as is."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    out = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    return {k: v.float().contiguous() for k, v in out.items() if not k.startswith("var_conv.") and torch.is_tensor(v)}
