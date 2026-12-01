"""The full network of GRL: GRL (the encoder of encoder.py, then conv_after_body with the long residual and
conv_last with the image residual; restore() of dbis/restore.py) and fold() (the authors' checkpoint -> the state
dict). See dbis/grl/__init__.py."""
import re

import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as FP
from .encoder import GRLEncoder

DERIVED = re.compile(r"(^|\.)(table_\w+|index_\w+|mask_\w+|relative_coords_table|relative_position_index|attn_mask)$")


class GRL(Restorer, GRLEncoder):
    """GRL-B for image deblurring (upscale 1, upsampler ""). forward(x [B, 3, H, W] in [0, 1]) -> the restored image:
    reflect pad to a multiple of 96, subtract the RGB mean, conv_first, the stages, conv_after_body + residual,
    conv_last + the input, add the mean back, crop. tile: None (whole frame, the benchmark's GRL-B row) or 480 with
    overlap 48 (the authors' test protocol, engines/base.py forward_tile: uniform average; GRL-B_tiled rows).

    fast (dbisf): the same network through blocks/fast.py (precomputed attention biases, fused attention, float16
    with a float32 residual stream; see there), with precision "fp16"; precision "fp32" runs the exact path. Frames
    whose fast output is not finite are recomputed by the exact path in float32 (counted in self.fallbacks).
    batch: tiles per network call (dbisf-GRL-Btiled: all 6 tiles of a 1280x720 frame in one call)."""
    kind = "image"
    train_checkpoint = ("EfficientMixAttnTransformerBlock",)

    def __init__(self, in_channels=3, embed_dim=180, depths=(4, 4, 8, 8, 8, 4, 4), num_heads_window=(3,) * 7,
                 num_heads_stripe=(3,) * 7, window_size=12, stripe_size=(48, 96), stripe_groups=(None, None),
                 stripe_shift=True, mlp_ratio=2.0, anchor_window_down_factor=4, local_connection=True, img_range=1.0,
                 tile=None, tile_overlap=48, precision="fp32", fast=False, batch=1):
        super().__init__(in_channels, embed_dim, depths, num_heads_window, num_heads_stripe, window_size, stripe_size,
                         stripe_groups, stripe_shift, mlp_ratio, anchor_window_down_factor, local_connection,
                         img_range)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.conv_last = nn.Conv2d(embed_dim, in_channels, 3, 1, 1)
        self.tile, self.tile_overlap, self.batch = tile, tile_overlap, batch
        self.fast = fast
        self.precision = "fp16" if fast and precision == "fp32" else precision
        self._fw, self._fb, self._plans, self.fallbacks = None, None, {}, 0

    def forward(self, x):
        h, w = x.shape[2:]
        x = self.normalize(self.check_image_size(x))
        x_first = self.conv_first(x)
        res = self.conv_after_body(self.features(x_first)) + x_first
        x = x + self.conv_last(res)
        x = x / self.img_range + self.mean(x)
        return x[:, :, :h, :w]

    # ---------------------------------------------------------------- dbisf
    def fast_prepare(self, size):
        """The float16 weights and the attention biases (once), the border masks of an input of size (H, W) (kept
        for the last 4 sizes)."""
        if self._fw is None:
            self._fw, self._fb = FP.setup(self), FP.biases(self)
        hp, wp = (-(-s // self.pad_size) * self.pad_size for s in size)
        if (hp, wp) not in self._plans:
            if len(self._plans) >= 4:
                self._plans.pop(next(iter(self._plans)))
            self._plans[(hp, wp)] = FP.borders(self, (hp, wp), self.conv_first.weight.device)
        return self._plans[(hp, wp)]

    def fast_body(self, x, bd):
        """x [B, 3, Hp, Wp] padded and mean-subtracted (float32), bd its border masks -> float32; the part
        torch.compile compiles."""
        with torch.autocast("cuda", enabled=False):
            return FP.body(self, self._fw, self._fb, bd, x.float())

    def fast_forward(self, x, body=None):
        h, w = x.shape[2:]
        bd = self.fast_prepare((h, w))
        x = self.normalize(self.check_image_size(x.float()))
        y = (body or self.fast_body)(x, bd)
        y = y / self.img_range + self.mean(y)
        return y[:, :, :h, :w]

    def _run_images(self, t, o):
        if not self.fast or o["precision"] == "fp32":
            return super()._run_images(t, o)
        y = self.fast_forward(t, getattr(self, "_compiled", None))
        bad = ~torch.isfinite(y).flatten(1).all(1)
        if bool(bad.any()):
            self.fallbacks += int(bad.sum())
            with torch.autocast(t.device.type, enabled=False):
                y[bad] = self.forward(t[bad].float()).float()
        return y.float()

    def _tiled(self, x, o):
        """dbisf: the tiles of the authors' forward_tile (engines/base.py, as the benchmark adapter runs it): square,
        min(tile, H, W) on a side (Restorer._tiled, which dbis uses, cuts min(tile, H) x min(tile, W) tiles: the same
        plan when both sides are at least 480)."""
        if self.fast and isinstance(o["tile"], int):
            o = dict(o, tile=min(o["tile"], *x.shape[-2:]))
        return super()._tiled(x, o)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compiled", torch.compile(self.fast_body, mode=mode))   # dynamic after a 2nd size

    def _defaults(self):
        return {"tile": self.tile, "tile_overlap": self.tile_overlap, "window": None, "batch": self.batch,
                "precision": self.precision}


def fold(sd):
    """The authors' Lightning checkpoint (key "state_dict", names prefixed "model.") or a plain state dict -> the state
    dict of GRL: the prefix dropped, the derived tables / indices / masks (rebuilt per input size) left out."""
    sd = sd.get("state_dict", sd)
    out = {}
    for k, v in sd.items():
        k = k[6:] if k.startswith("model.") else k
        if not DERIVED.search(k):
            out[k] = v.float().contiguous()
    return out
