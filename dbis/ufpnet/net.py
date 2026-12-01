"""The full network of UFPNet: UFPNet (the encoder of encoder.py, then the NAFNet decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> the state dict of UFPNet). See dbis/ufpnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.nafblock import NAFBlock
from .encoder import UFPNetEncoder, tlc_window


class UFPNet(Restorer, UFPNetEncoder):
    """UFPNet_code_uncertainty (width 64, enc 1, 1, 1, 28; middle 1; dec 1, 1, 1, 1; 19 x 19 kernels).
    tlc=False: the plain network (global channel attention, leaderboard row UFPNet); tlc=True: the authors'
    UFPNet_code_uncertainty_Local (TLC windows 1.5 x the 256 training crop, row UFPNet_TLC).
    forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W] (reflect-padded to a multiple of 16 inside, cropped back,
    clamped to [0, 1] as the authors do). The kernel estimation adds Gaussian noise (torch.randn_like), so seed the
    torch RNG for repeatable outputs. Defaults of restore: whole frame, batch 1, fp16 autocast (the benchmark's runs).
    fast=True (dbisf): the same weights and state dict, run by blocks/fast.py (folded norms and scales, the kernel
    channels permuted so the flow works on contiguous halves, float16 channels_last, fast TLC cells); restore()
    compiles it by default (torch.compile, mode compile_mode, with CUDA graphs for max-autotune)."""
    kind = "image"
    train_checkpoint = ("NAFBlock", "NAFBlockKernel")

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), kernel_size=19, tlc=False,
                 train_crop=256, precision="fp16", fast=False, compile_mode="max-autotune"):
        super().__init__(width, enc, middle, kernel_size, tlc, train_crop)
        self.precision, self.fast, self.compile_mode = precision, fast, compile_mode
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for i, n in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            k = tlc_window(tlc, train_crop, len(enc) - 1 - i)
            self.decoders.append(nn.Sequential(*[NAFBlock(c, k) for _ in range(n)]))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, inp):
        return FB.forward_fast(self, inp) if self.fast else self._forward_plain(inp)

    def _forward_plain(self, inp):
        h, w = inp.shape[-2:]
        inp = self.pad(inp)
        *skips, x = self.encode(inp)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(up(x) + skip)
        return torch.clamp(self.ending(x) + inp, 0.0, 1.0)[..., :h, :w]

    # ---------------------------------------------------------------- dbisf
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
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))
            object.__setattr__(self, "_compiled_mode", mode)

    def _run_images(self, t, o):
        if not self.fast:
            return super()._run_images(t, o)
        dt = torch.float16 if o["precision"] == "fp16" else torch.float32
        FB.ensure_fast(self, t.device, dt)
        fwd = getattr(self, "_compiled", None)
        with torch.no_grad(), torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            if fwd is None or not getattr(self, "_use_compiled", True):
                return self.forward(t).float()
            if getattr(self, "_compiled_mode", "") in ("max-autotune", "reduce-overhead"):
                torch.compiler.cudagraph_mark_step_begin()      # CUDA graphs: the output is copied out
                return fwd(t).float().clone()
            return fwd(t).float()

    def train_forward(self, x):
        """Training (dbis/train.py) runs the dbis graph for dbis and dbisf alike (the fast tensors are derived)."""
        return self._forward_plain(x)


def fold(sd):
    """The authors' state dict (key "params" of net_g_latest.pth) -> the state dict of UFPNet: the same names
    ("module." prefixes stripped), float32."""
    return {k[7:] if k.startswith("module.") else k: v.float().contiguous() for k, v in sd.items()}
