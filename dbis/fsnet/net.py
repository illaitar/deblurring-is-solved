"""The full network of FSNet (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the authors'
checkpoint -> our state dict, an identity up to the "module." prefix). See dbis/fsnet/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.layers import BasicConv
from .blocks.resblock import DBlock, DBlock1
from .encoder import FSNetEncoder


class FSNet(Restorer, FSNetEncoder):
    """FSNet (num_res 16, 13.28 M parameters, the GoPro release). forward(x [B, 3, H, W] in [0, 1]) -> the full-scale
    output; reflect-padded to a multiple of 8 and cropped back, as the authors' eval.py. Default of restore: the whole
    frame in float32 (the benchmark preset).

    fast=True (dbisf): the same weights and state dict, run by blocks/fast.py (local means as band-matrix products,
    the dynamic filter as a depthwise conv, no coarse outputs), padded with replicate as the benchmark ran the
    authors' code, float16 autocast; restore() compiles it by default (torch.compile, mode compile_mode)."""
    kind = "image"
    train_checkpoint = ("ResBlock",)

    def __init__(self, num_res=16, base_channel=32, fast=False, precision=None, compile_mode="max-autotune"):
        super().__init__(num_res, base_channel)
        b = base_channel
        self.Decoder = nn.ModuleList([DBlock(b * 4, num_res), DBlock(b * 2, num_res), DBlock1(b, num_res)])
        self.Convs = nn.ModuleList([BasicConv(b * 4, b * 2, kernel_size=1, relu=True, stride=1),
                                    BasicConv(b * 2, b, kernel_size=1, relu=True, stride=1)])
        self.ConvsOut = nn.ModuleList([BasicConv(b * 4, 3, kernel_size=3, relu=False, stride=1),
                                       BasicConv(b * 2, 3, kernel_size=3, relu=False, stride=1)])
        self.fast = fast
        self.precision = precision or ("fp16" if fast else "fp32")
        self.compile_mode = compile_mode

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward_all(self, x):
        """x padded to a multiple of 8 -> [1/4, 1/2, 1/1] outputs, as the authors' FSNet.forward."""
        res1, res2, z, x_2, x_4 = self.encode(x)
        z = self.Decoder[0](z)
        o4 = self.ConvsOut[0](z) + x_4
        z = self.Convs[0](torch.cat([self.feat_extract[3](z), res2], dim=1))
        z = self.Decoder[1](z)
        o2 = self.ConvsOut[1](z) + x_2
        z = self.Convs[1](torch.cat([self.feat_extract[4](z), res1], dim=1))
        z = self.feat_extract[5](self.Decoder[2](z))
        return [o4, o2, z + x]

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.fast:
            xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % 8 or w % 8) else x
            return FB.forward(self, xp)[..., :h, :w]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="reflect") if (h % 8 or w % 8) else x
        return self.forward_all(xp)[2][..., :h, :w]

    def train_forward(self, x):
        return self.forward_all(x)

    # ---------------------------------------------------------------- dbisf: compiled by default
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
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size (RealBlur has many)
            object.__setattr__(self, "_compiled", torch.compile(self._fast_padded, mode=mode, dynamic=False))

    def _fast_padded(self, x):
        return FB.forward(self, x)

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast or fwd is None or not getattr(self, "_use_compiled", True):
            return super()._run_images(t, o) if not self.fast else self._run_eager(t, o)
        # the replicate padding to a multiple of 8 outside the graph, so frames of nearly the same size share one graph
        h, w = t.shape[-2:]
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        FB.prepare(t.shape[-2], t.shape[-1], t.device)
        torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs (mode max-autotune): the output is copied out
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def _run_eager(self, t, o):
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return self.forward(t).float()


def fold(sd):
    """The authors' state dict (key "model" of gopro.pkl) -> ours: the same tensors, "module." stripped."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
