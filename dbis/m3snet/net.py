"""The full network of M3SNet (encoder.py, then the multi-scale skip fusion and the decoder) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nafnet.encoder import tlc_window
from ..nafnet.net import fold as _nafnet_fold
from ..restore import Restorer
from .blocks import fast as FB
from .blocks.nafblock import Block
from .encoder import M3SNetEncoder


def _up(c):
    return nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2))


class M3SNet(Restorer, M3SNetEncoder):
    """M3SNet (width 32 or 64; enc 1, 1, 1, 28; one attention bottleneck; dec 1, 1, 1, 1).
    tlc: None (plain M3SNet, global channel attention) or "exact" (the authors' M3SNetLocal of test.py: train_size 256,
    base 384). forward(x [B, 3, H, W] in [0, 1]) replicate-pads to a multiple of 16 and crops back, as the benchmark
    adapter does (the authors' own forward zero-pads and does not crop; no difference at 1280x720).
    fast=True (dbisf): the same weights and state dict, run on channels-last token maps (blocks/fast.py), with the fast
    TLC window of dbisf-NAFNet-64 for tlc="exact"; restore() then runs in float16 and compiles by default
    (torch.compile, mode compile_mode). scales: the float16 range scales of blocks/fast.py prepare() ({"stream_scale": S,
    "block_scales": {block: [a, c]}}; registry args of the dbisf models), used only by the float16 weight copies."""
    kind = "image"
    train_checkpoint = ("Block", "Attention")

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), tlc=None, train_crop=256,
                 fast=False, compile_mode="max-autotune", scales=None):
        if tlc not in (None, "exact"):
            raise ValueError("tlc: None or 'exact'")
        super().__init__(width, enc, middle, tlc, train_crop, fast)
        self.fast, self.compile_mode, self.scales = fast, compile_mode, scales
        win = lambda s: tlc_window(tlc, train_crop, s)
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for i, n in enumerate(dec):
            self.ups.append(_up(c))
            c //= 2
            self.decoders.append(nn.Sequential(*[Block(c, win(len(enc) - 1 - i), fast) for _ in range(n)]))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        # multi-scale skip fusion: middle[0..2] fuse scale s with the upsampled s+1, middle[3..4] repeat it once
        fuse_scales = (0, 1, 2, 0, 1)
        self.middle = nn.ModuleList([nn.Sequential(Block(width << s, win(s), fast)) for s in fuse_scales])
        self.middle_ups = nn.ModuleList([_up(width << (s + 1)) for s in fuse_scales])
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: FB.prepare(m))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}

    # ---------------------------------------------------------------- dbisf
    def prepare(self):
        """dbisf: the float16 weight copies (done by load_state_dict; call again after changing the weights)."""
        FB.prepare(self)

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
            setattr(cfg, key, max(getattr(cfg, key), 64))
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        h, w = t.shape[-2:]
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        if self.fast:
            return FB.forward(self, inp)[..., :h, :w]
        *encs, x = self.encode(inp)
        n = len(encs)
        fuse = [self.middle[i](encs[i] + self.middle_ups[i](encs[i + 1])) for i in range(n - 1)] + [encs[-1]]
        for i in range(n - 2):
            fuse[i] = self.middle[i + 3](fuse[i] + self.middle_ups[i + 3](fuse[i + 1]))
        for up, dec, skip in zip(self.ups, self.decoders, reversed(fuse)):
            x = dec(up(x) + skip)
        return (self.ending(x) + inp)[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike (the dbis path of forward)."""
        fast = self.fast
        object.__setattr__(self, "fast", False)
        try:
            return self(x)
        finally:
            object.__setattr__(self, "fast", fast)


def fold(sd):
    """The authors' checkpoint (key "state_dict", "module." stripped) -> our state dict: the NAFBlock folding of
    dbis/nafnet (LayerNorm affine into conv1/conv4, beta/gamma into conv3/conv5, sca.1 -> sca); the attention,
    fusion and up/down convs keep their tensors. float64 math, float32 out."""
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    return _nafnet_fold(sd)
