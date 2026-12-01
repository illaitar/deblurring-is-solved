"""The full network of Ghost-DeblurGAN (FPNGhostNet with HIN norms, config fpn_ghostnet_gm_hin) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as _fast
from .blocks.fpn_parts import FPNHead, GhostModule, ghost_norm_relu
from .encoder import GhostDeblurGANEncoder


class GhostDeblurGAN(Restorer, GhostDeblurGANEncoder):
    """forward(x [B, 3, H, W] in [0, 1]): replicate pad to a multiple of 32 (the benchmark adapter), map to [-1, 1],
    FPN + heads, tanh residual, clamp, back to [0, 1], crop. BatchNorms of the backbone use the statistics of the
    input (the authors' train-mode inference), so run one frame per batch (the default)."""
    kind = "image"
    train_checkpoint = ("GhostBottleneck",)
    mult = 32

    def __init__(self, num_filters=64, num_filters_fpn=128, fast=False):
        super().__init__(num_filters_fpn)
        self.fast = fast
        for i in range(1, 5):
            setattr(self, f"head{i}", FPNHead(num_filters_fpn, num_filters, num_filters))
        self.smooth = ghost_norm_relu(4 * num_filters, num_filters)
        self.smooth2 = ghost_norm_relu(num_filters, num_filters // 2)
        self.final = GhostModule(num_filters // 2, 3, kernel_size=3, bias=True)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    def prepare_fast(self):
        """dbisf: the derived weights of the fast path (blocks/fast.py), after the weights are loaded and moved."""
        _fast.prepare(self)
        self._fast_ready = True

    def generator(self, x):
        """The authors' FPNGhostNet.forward on x in [-1, 1]."""
        map0, map1, map2, map3, map4 = self.fpn(x)
        map4 = F.interpolate(self.head4(map4), scale_factor=8, mode="nearest")
        map3 = F.interpolate(self.head3(map3), scale_factor=4, mode="nearest")
        map2 = F.interpolate(self.head2(map2), scale_factor=2, mode="nearest")
        map1 = self.head1(map1)
        s = self.smooth(torch.cat([map4, map3, map2, map1], dim=1))
        s = self.smooth2(F.interpolate(s, scale_factor=2, mode="nearest") + map0)
        s = F.interpolate(s, scale_factor=2, mode="nearest")
        return torch.clamp(torch.tanh(self.final(s)) + x, min=-1, max=1)

    def forward(self, x):
        if self.fast:
            if not getattr(self, "_fast_ready", False):
                self.prepare_fast()
            return _fast.forward(self, x)
        h, w = x.shape[-2:]
        x = x * 2.0 - 1.0
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % 32 or w % 32) else x
        return ((self.generator(x) + 1.0) / 2.0)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (key "model" of fpn_ghostnet_gm_hin.h5, DataParallel names) -> our state dict: strip
    "module.", drop the duplicate views fpn.enc0-4 of fpn.features and the BatchNorm running buffers (never used:
    the authors infer in train mode)."""
    out = {}
    for k, v in sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        if k.startswith("fpn.enc") or k.endswith(("running_mean", "running_var", "num_batches_tracked")):
            continue
        out[k] = v.float().contiguous()
    return out
