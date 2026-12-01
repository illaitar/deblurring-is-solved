"""The full network of DeepDeblur (the authors' PyTorch MSResNet) and fold(). See dbis/deepdeblur/__init__.py."""
import torch

from ..restore import Restorer
from .blocks import fast as _fast
from .encoder import DeepDeblurEncoder


class DeepDeblur(Restorer, DeepDeblurEncoder):
    """Multi-scale ResNet: 3 scales x (head conv, 19 ResBlocks k5, tail conv), coarse to fine, with a conv + PixelShuffle
    up path. forward(x [B, 3, H, W] in [0, 1]) -> the finest output in [0, 1] (not clamped). As the authors' demo and
    the benchmark adapter: replicate pad to a multiple of 4, input pyramid by skimage pyramid_gaussian on 0..255,
    output[0] / 255, crop back. restore() defaults: whole frame, fp32.

    fast=True (dbisf-DeepDeblur*): the same state dict, inference only, through blocks/fast.py (float16 channels_last,
    weights cast once on the first call or by prepare_fast(), cuDNN fused conv + bias + ReLU); restore() defaults:
    whole frame, fp16."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, *args, fast=False, **kw):
        super().__init__(*args, **kw)
        self.fast = fast

    def _defaults(self):
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    def prepare_fast(self, dtype=torch.float16):
        _fast.prepare(self, dtype)
        return self

    def _compile(self, mode):
        if self.fast and getattr(self, "_fast_ready", None) is None:
            self.prepare_fast()                  # weights cast before tracing, not inside the compiled forward
        super()._compile(mode)

    def forward(self, x):
        if self.fast:
            if getattr(self, "_fast_ready", None) != (x.device, getattr(self, "_fast_dtype", torch.float16)):
                _fast.prepare(self, getattr(self, "_fast_dtype", torch.float16))
            return _fast.forward(self, x)
        h, w = x.shape[-2:]
        y = self.run(self._pad_input(x))[0] + self.mean
        return (y / self.rgb_range)[..., :h, :w]

    def train_forward(self, x):
        if self.fast:
            raise RuntimeError("DeepDeblur(fast=True) is for inference; train the dbis model (fast=False)")
        return self(x)


def fold(sd):
    """The authors' state dict (key "G" of models/model-*.pt) -> ours: the same names, nothing folded."""
    return {k: v.float().contiguous() for k, v in sd.items()}
