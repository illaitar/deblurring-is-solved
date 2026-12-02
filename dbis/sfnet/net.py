"""The full network of SFNet (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the authors'
checkpoint -> our state dict: the names are the authors', so it only converts to float32). See dbis/sfnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.layers import BasicConv
from .blocks.stages import DBlock
from .encoder import SFNetEncoder


class SFNet(Restorer, SFNetEncoder):
    """Three-scale U-Net of ResBlocks with frequency-split filters. tlc=False: global pooling (the authors' mode 'train',
    leaderboard row SFNet); tlc=True: local mean windows of base 80 (the authors' test mode for GOPRO, row SFNet_TLC).
    forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (the authors' outputs[2]); the input is
    replicate-padded to a multiple of 8 and cropped back, as the benchmark adapter does. Default precision fp16
    (autocast), as the benchmark ran both rows.
    fast=True (dbisf): the same weights and state dict through blocks/fast.py (weights prepared once per precision in
    channels_last, Triton 3x3 convs with fused GELU / residual at 32 and 64 channels, Gap / Patch_ap as one affine map,
    the dynamic filter as a depthwise conv, no coarse outputs); inference only."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, num_res=16, base_channel=32, tlc=False, precision="fp16", fast=False):
        super().__init__(num_res, base_channel, tlc)
        c = base_channel
        self.precision = precision
        self.tlc = tlc
        self.fast = fast
        self.Decoder = nn.ModuleList([DBlock(c * 4, num_res, tlc), DBlock(c * 2, num_res, tlc), DBlock(c, num_res, tlc)])
        self.Convs = nn.ModuleList([
            BasicConv(c * 4, c * 2, kernel_size=1, relu=True, stride=1),
            BasicConv(c * 2, c, kernel_size=1, relu=True, stride=1),
        ])
        self.ConvsOut = nn.ModuleList([
            BasicConv(c * 4, 3, kernel_size=3, relu=False, stride=1),
            BasicConv(c * 2, 3, kernel_size=3, relu=False, stride=1),
        ])

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward_all(self, x):
        """x already padded -> [1/4, 1/2, 1/1] outputs (the authors' list; training uses all three)."""
        res1, res2, z, x_2, x_4 = self.encode(x)
        z = self.Decoder[0](z)
        o4 = self.ConvsOut[0](z) + x_4
        z = self.Decoder[1](self.Convs[0](torch.cat([self.feat_extract[3](z), res2], dim=1)))
        o2 = self.ConvsOut[1](z) + x_2
        z = self.Decoder[2](self.Convs[1](torch.cat([self.feat_extract[4](z), res1], dim=1)))
        return [o4, o2, self.feat_extract[5](z) + x]

    # ---------------------------------------------------------------- dbisf
    @torch.compiler.disable
    def prepare_fast(self, dtype=torch.float16, **kw):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it again after the weights change). kw: FastWeights options (triton, triton_max_c, ...)."""
        name = "fast_" + str(dtype).split(".")[-1]
        with torch.no_grad():
            self.add_module(name, fastpath.FastWeights(self, dtype, **kw))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        if self.fast:                 # the weights first: no graph break in the compiled forward
            if getattr(self, "fast_float16", None) is None:
                self.prepare_fast(torch.float16)
            if getattr(self, "fast_float32", None) is None:
                self.prepare_fast(torch.float32)
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size
        if getattr(self, "_compiled", None) is None:
            object.__setattr__(self, "_compile_mode", mode)
        super()._compile(mode)

    def restore(self, frames, *, compile=False, **kw):
        """As Restorer.restore; dbisf: compile=False runs eager even after an earlier compiled call (test sets with
        many frame sizes run eager, fixed-size ones compiled, in one process)."""
        if self.fast:
            object.__setattr__(self, "_use_compiled", bool(compile))
        return super().restore(frames, compile=compile, **kw)

    def _run_images(self, t, o):
        if not self.fast:                                               # dbis: unchanged
            return super()._run_images(t, o)
        fwd = getattr(self, "_compiled", None) if getattr(self, "_use_compiled", True) else None
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            if fwd is None:
                return self.forward(t).float()
            if getattr(self, "_compile_mode", None) in ("reduce-overhead", "max-autotune"):
                torch.compiler.cudagraph_mark_step_begin()             # CUDA graphs: the output is copied out
                return fwd(t).float().clone()
            return fwd(t).float()

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.fast:
            xp = self._pad8(x)
            return fastpath.forward(self, self._fast_weights(xp), xp)[..., :h, :w]
        return self.forward_all(self._pad8(x))[2][..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "model" of GOPRO.pkl) -> ours (same names; BatchNorm buffers kept)."""
    return {k: v.float().contiguous() if v.is_floating_point() else v for k, v in sd.items()}
