"""The full network of Stoformer (encoder of encoder.py, then the decoder; restore() of dbis/restore.py) and fold().
See dbis/stoformer/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.sampling import OutputProj, Upsample
from .blocks.stoblock import BasicStoformerLayer, StoTransformerBlock
from .encoder import DEPTHS, HEADS, StoformerEncoder


class Stoformer(Restorer, StoformerEncoder):
    """U-shaped Stoformer (Stoformer(img_size=128, embed_dim=32, win_size=8, token_mlp='leff') of the GoPro release).
    forward(x) takes [B, 3, H, W] in [0, 1], any H, W (replicate-padded to a multiple of 128 inside, as the benchmark
    runs the authors' code, cropped back). tiled=False: the whole frame (leaderboard "Stoformer"); tiled=True: the
    authors' test_Deblur.py split, 512 px crops with 32 px overlap, mean merge (leaderboard "Stoformer_tiled").
    Both presets run in float16 autocast, as the benchmark runs."""
    kind = "image"
    train_checkpoint = ("StoTransformerBlock",)

    def __init__(self, embed_dim=32, win_size=8, mlp_ratio=4.0, depths=DEPTHS, num_heads=HEADS, tiled=False,
                 fast=False):
        super().__init__(embed_dim, win_size, mlp_ratio, depths, num_heads)
        e = embed_dim
        self.tiled, self.fast = tiled, fast
        ch_up = (e * 16, e * 16, e * 8, e * 4)
        for i in range(4):
            setattr(self, f"upsample_{i}", Upsample(ch_up[i], e * 2 ** (3 - i)))
            setattr(self, f"decoderlayer_{i}",
                    BasicStoformerLayer(e * 2 ** (4 - i), depths[5 + i], num_heads[5 + i], win_size, mlp_ratio))
        self.output_proj = OutputProj(2 * e, 3)
        if fast:
            for m in self.modules():
                if isinstance(m, StoTransformerBlock):
                    m.fast = True
            for m in self.conv.blocks:       # the 1/16 bottleneck: scores too far apart for one reference
                m.exact = True

    def forward(self, x):
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) else x
        if self.fast:        # dbisf: the padded frame is what gets compiled (a few shapes per test set, not one per frame)
            core = getattr(self, "_core_c", None) or self._core
            return core(xp)[..., :h, :w]
        return self._core(xp)[..., :h, :w]

    def _core(self, xp):
        feats, sizes = self.encode(xp)
        y = feats[4]
        H, W = sizes[4]
        for i in range(4):
            y = getattr(self, f"upsample_{i}")(y, H, W)
            H, W = sizes[3 - i]
            y = getattr(self, f"decoderlayer_{i}")(torch.cat([y, feats[3 - i]], -1), H, W)
        return xp + self.output_proj(y, H, W)

    def train_forward(self, x):
        return self(x)

    def _defaults(self):
        # dbisf tiled: all tiles of a 720p frame (6) in one call
        return {"tile": 512 if self.tiled else None, "tile_overlap": 32, "window": None,
                "batch": 6 if (self.fast and self.tiled) else 1, "precision": "fp16"}

    def _compile(self, mode):
        """dbisf: compile the network on the padded frame (forward pads and crops outside the compiled function)."""
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_core_c", None) is None:
            import torch._dynamo
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            object.__setattr__(self, "_core_c", torch.compile(self._core, mode=mode, dynamic=False))

    def _tiled(self, x, o):
        """As the authors' split (and the benchmark): a frame smaller than the tile is replicate-padded to the tile
        first and cropped back; the tile starts are those of dbis/restore.py (the same as the authors')."""
        _, _, h, w = x.shape
        t = o["tile"] if isinstance(o["tile"], int) else max(o["tile"])
        ph, pw = max(0, t - h), max(0, t - w)
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return super()._tiled(x, o)[..., :h, :w]


def fold(sd):
    """The authors' state dict (key "state_dict" of sto_gopro.pth) -> the state dict of Stoformer (same names,
    float32, without a "module." prefix)."""
    sd = sd.get("state_dict", sd)
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() if v.is_floating_point() else v
            for k, v in sd.items()}
