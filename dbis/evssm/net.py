"""The full network of EVSSM: the encoder of encoder.py, decoder_level3..1, the output conv; restore() of
dbis/restore.py. fold() turns the authors' checkpoint into its state dict. See dbis/evssm/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.resize import Upsample
from .encoder import EVSSMEncoder, level


class EVSSM(Restorer, EVSSMEncoder):
    """U-Net of EVS blocks (6, 6, 12 encoder; 12, 6, 6 decoder; dim 48), the GoPro / RealBlur releases.
    forward(x [1, 3, H, W] in [0, 1]) -> [1, 3, H, W], not clamped; replicate-padded to a multiple of 8 and cropped
    back, as the benchmark adapter does. Defaults of restore: whole frame, batch 1, fp16 autocast (the benchmark's
    preset; the selective scan and the FFT filter run in float32 as in the authors' code).
    patch, windows: the scan windows. The authors' release: patch 384, windows "block" (overlapping windows of the
    block input at 384 / 192 / 96, averaged). The UniMotionDeblur release (dbis-EVSSM-UniMotionDeblur): patch 256,
    windows "scan" (the selective scan alone in 256 / 128 / 64 windows, the DeepRFTv3 fork), precision "fp32".
    fast=True (dbisf): the same weights, the forward of blocks/fast.py (channels-last maps, the scan as one Triton
    kernel with the dt projection fused in, EDFFN's FFT filter as a 64x64 matrix per channel); fast_setup() (called
    by restore, or by hand before a bare forward) derives the filter matrices from the weights. windows "block" only."""
    kind = "image"
    train_checkpoint = ("EVS",)

    def __init__(self, dim=48, num_blocks=(6, 6, 12), precision="fp16", fast=False, patch=384, windows="block"):
        super().__init__(dim, num_blocks, patch, windows)
        if fast and windows != "block":
            raise ValueError("fast (dbisf) implements the authors' block windows only (windows='block')")
        self.precision = precision
        self.fast = fast
        self.decoder_level3 = level(dim * 4, num_blocks[2], patch // 4, windows)
        self.up3_2 = Upsample(dim * 4)
        self.decoder_level2 = level(dim * 2, num_blocks[1], patch // 2, windows)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = level(dim, num_blocks[0], patch, windows)
        self.output = nn.Conv2d(dim, 3, 3, 1, 1, bias=False)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if o["batch"] != 1 and self.windows == "block":
            raise ValueError("EVSSM restores one frame per call (batch 1), as the authors' window code")

    @torch.no_grad()
    def fast_setup(self):
        """dbisf: per EVS block the tensors blocks/fast.py takes (float16 copies for the matmuls, EDFFN's filter as
        64x64 matrices), from the current weights (not in the state dict; call again after loading other weights)."""
        from .blocks.evs import EVS
        from .blocks.fast import fast_params
        for m in self.modules():
            if isinstance(m, EVS):
                m.fast_p = {dt: fast_params(m, dt) for dt in (torch.float16, torch.float32)}
        self._fast_ready = True

    def fast_compile(self, mode="default", compiler=None):
        """dbisf: compile the EVS block function (one graph per level and orientation, shared by the blocks), the
        few layers between levels stay eager. compiler(fn) replaces torch.compile (the benchmark harness's)."""
        from .blocks.fast import evs_block
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        object.__setattr__(self, "_fast_block", compiler(evs_block) if compiler else
                           torch.compile(evs_block, mode=mode, dynamic=False))

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_fast_block", None) is None:
            self.fast_compile(mode)

    def restore(self, frames, **kw):
        if self.fast and not getattr(self, "_fast_ready", False):
            self.fast_setup()
        return super().restore(frames, **kw)

    def forward(self, inp):
        if self.fast:
            from .blocks.fast import evs_block, forward_fast
            return forward_fast(self, inp, getattr(self, "_fast_block", None) or evs_block)
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        e1, e2, e3 = self.encode(inp)
        d2 = self.decoder_level2(self.up3_2(self.decoder_level3(e3)) + e2)
        d1 = self.decoder_level1(self.up2_1(d2) + e1)
        return (self.output(d1) + inp)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params" of net_g_GoPro.pth, net_g_realblur_j.pth, net_g_realblur_r.pth; key
    "params_ema" of the UniMotionDeblur ckpts/EVSSM/uniMotionDeblur.pth) -> the state dict of EVSSM: the same names,
    float32."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
