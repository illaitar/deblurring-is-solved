"""The full network of NAFNet+ORNet: NAFNetPlusORNet (NAFNet-64 of dbis.nafnet, 8-bit rounding, the ORNet refiner;
restore() of dbis/restore.py) and fold() (the two checkpoints -> one state dict). See dbis/ornet/__init__.py."""
import torch
import torch.nn as nn

from ..nafnet.net import NAFNet, fold as nafnet_fold
from ..restore import Restorer
from .blocks.refiner import ORNet


class NAFNetPlusORNet(Restorer, nn.Module):
    """base (NAFNet-64 GoPro, plain) -> clamp to [0, 1] -> 8-bit rounding (quantize=True: the authors refine saved PNGs)
    -> refiner (ORNet with strength cond, 0.3 in the authors' test script and the benchmark).
    restore(frames, ...) is the inference call (dbis/restore.py); forward(x) takes [B, 3, H, W] in [0, 1], any H, W
    (both networks zero-pad to a multiple of 16 inside and crop back). Defaults of restore: the whole frame, one frame
    per call, float32 (the benchmark preset, BL_PRECISION=fp32)."""
    kind = "image"
    train_checkpoint = ("Block",)          # blocks recomputed in the backward pass with activation checkpointing (train.py)

    def __init__(self, cond=0.3, quantize=True):
        super().__init__()
        self.base = NAFNet(64, (1, 1, 1, 28), 1, (1, 1, 1, 1), tlc=None)
        self.refiner = ORNet()
        self.cond = cond
        self.quantize = quantize

    def forward(self, x):
        y = self.base(x).float().clamp(0, 1)
        if self.quantize:
            y = torch.floor(y * 255.0 + 0.5) / 255.0
        return self.refiner(y, self.cond)

    def train_forward(self, x):
        """Training (dbis/train.py): the rounding passes no gradient, so only the refiner learns through it."""
        return self(x)


def fold(ornet_sd, nafnet_sd):
    """ORNet.pkl (a plain state dict) and NAFNet-GoPro-width64.pth (key "params"), in this order -> the state dict of
    NAFNetPlusORNet: each folded by dbis.nafnet.fold (LayerNorm scale and shift into conv1 / conv4, beta / gamma into
    conv3 / conv5; float64, stored float32), under refiner.* and base.*."""
    strip = lambda sd: {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    out = {f"base.{k}": v for k, v in nafnet_fold(strip(nafnet_sd)).items()}
    out.update({f"refiner.{k}": v for k, v in nafnet_fold(strip(ornet_sd)).items()})
    return out
