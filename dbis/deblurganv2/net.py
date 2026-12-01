"""The full network of DeblurGAN-v2 (FPNInception / FPNMobileNet of the authors' models/) and fold()."""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.fpn_head import FPNHead
from .blocks.norm import InstanceNorm
from .encoder import DeblurGANv2Encoder, up2


class DeblurGANv2(Restorer, DeblurGANv2Encoder):
    """backbone "inception" (fpn_inception.h5) or "mobilenet" (fpn_mobilenet.h5). bn_batch_stats=True normalises every
    BatchNorm with the statistics of the input frame (the authors run the generator in train mode at test time);
    False keeps the running statistics (the fastbl DeblurGANv2-MobileNet row). forward(x): [B, 3, H, W] in [0, 1],
    replicate-padded to a multiple of 32 (the benchmark adapter) and cropped back. Note that the norms see the padded
    frame and, with B > 1, BatchNorm statistics span the batch (restore() uses batch 1).

    fast=True (dbisf): the same weights and state dict through blocks/fast.py (merged 1x1 convs, folded scales,
    channels-last float16 weights prepared after load_state_dict, norms written for inductor); restore() runs it in
    float16 and compiles it by default (torch.compile, mode compile_mode, CUDA graphs)."""
    kind = "image"
    train_checkpoint = ("Block35", "Block17", "InvertedResidual")

    def __init__(self, backbone="inception", bn_batch_stats=True, fast=False, precision=None,
                 compile_mode="max-autotune", channels_last=None):
        super().__init__(backbone, bn_batch_stats)
        if channels_last is None:
            channels_last = os.environ.get("DBISF_CL", "1") == "1"
        self.fast_cl = channels_last
        self.fast_up = os.environ.get("DBISF_UP", "1") == "1"
        self.fpn_batch_stats, self.fast, self.compile_mode = bn_batch_stats, fast, compile_mode
        self.precision = precision or ("fp16" if fast else "fp32")
        nf_fpn, nf = (256, 128) if backbone == "inception" else (128, 64)
        self.head1, self.head2 = FPNHead(nf_fpn, nf, nf), FPNHead(nf_fpn, nf, nf)
        self.head3, self.head4 = FPNHead(nf_fpn, nf, nf), FPNHead(nf_fpn, nf, nf)
        self.smooth = nn.Sequential(nn.Conv2d(4 * nf, nf, 3, padding=1), InstanceNorm(nf), nn.ReLU())
        self.smooth2 = nn.Sequential(nn.Conv2d(nf, nf // 2, 3, padding=1), InstanceNorm(nf // 2), nn.ReLU())
        self.final = nn.Conv2d(nf // 2, 3, 3, padding=1)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: the fast weights of both precisions from the loaded weights (called after load_state_dict; again
        after moving the network to another device)."""
        if self.fpn.lateral0.weight.is_meta:
            return
        for dt in (torch.float16, torch.float32):
            self.add_module("fast_" + str(dt).split(".")[-1], FB.FastWeights(self, dt))

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per padded frame size
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        h, w = t.shape[-2:]          # padded here, so that frames of nearly the same size share one compiled graph
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def _forward_fast(self, inp):
        h, w = inp.shape[-2:]
        dev = inp.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1])
        with torch.autocast(dev, enabled=False):
            x = self._prep(inp.float())
            y = FB.forward(self, fw, x)
            return ((y + 1.0) / 2.0)[..., :h, :w].contiguous()

    def forward(self, inp):
        return self._forward_fast(inp) if self.fast else self._forward_plain(inp)

    def _forward_plain(self, inp):
        h, w = inp.shape[-2:]
        x = self._prep(inp)
        m0, m1, m2, m3, m4 = self.fpn(x)
        m4 = F.interpolate(self.head4(m4), scale_factor=8, mode="nearest")
        m3 = F.interpolate(self.head3(m3), scale_factor=4, mode="nearest")
        m2 = up2(self.head2(m2))
        m1 = self.head1(m1)
        s = up2(self.smooth(torch.cat([m4, m3, m2, m1], dim=1)))
        s = up2(self.smooth2(s + m0))
        y = torch.clamp(torch.tanh(self.final(s)) + x, -1, 1)
        return ((y + 1.0) / 2.0)[..., :h, :w]

    def train_forward(self, x):
        """Training runs the dbis graph for dbis and dbisf alike (the fast weights carry no gradients)."""
        return self._forward_plain(x)


def fold(sd):
    """The authors' checkpoint (key "model" of fpn_inception.h5 / fpn_mobilenet.h5) -> the state dict of DeblurGANv2.
    Drops the "module." prefix, the aliased backbone copies (fpn.inception.*, fpn.features.*, which also hold the
    unused ImageNet tail) and the running buffers of the affine-free InstanceNorms. No tensor is changed."""
    out = {}
    for k, v in sd.items():
        k = k[7:] if k.startswith("module.") else k
        if k.startswith(("fpn.inception.", "fpn.features.")):
            continue
        if k.endswith(("running_mean", "running_var", "num_batches_tracked")) and \
                k.rsplit(".", 1)[0] + ".weight" not in {kk[7:] if kk.startswith("module.") else kk for kk in sd}:
            continue
        out[k] = v.float().contiguous() if v.is_floating_point() else v
    return out
