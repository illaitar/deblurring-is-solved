"""The full network of ALGNet (restore() of dbis/restore.py) and fold() (the authors' checkpoint -> our state dict).
See dbis/algnet/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.basicblock import BasicBlock
from .encoder import ALGNetEncoder, tlc_window


class ALGNet(Restorer, ALGNetEncoder):
    """U-Net of ALGNet blocks with multi-scale input features. Defaults: the released ALGNet (width 32, enc 1, 1, 1, 28;
    middle 1; dec 1, 1, 1, 1). tlc: False (plain, global mean in Llayer) or True (ALGNetLocal: window mean, base 384 at
    the 256 training crop). forward(x [B, 3, H, W] in [0, 1]) -> the full-resolution output (outs[-1] of the authors);
    H, W replicate-padded to a multiple of 16 as the benchmark adapter does (the authors' own zero pad is then a no-op).
    Preset of restore(): whole frame, fp16 autocast (the Mamba part runs in float32, as the authors force it).
    fast=True (dbisf): the same weights and state dict; every block runs blocks/fast.py (norm scales folded into the
    next 1x1, Mamba on the channels-first map with float16 products and the Triton scan of blocks/scan_triton.py);
    restore() compiles it by default (torch.compile mode compile_mode; compile=False runs it eager)."""
    kind = "image"
    train_checkpoint = ("BasicBlock",)

    def __init__(self, width=32, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), tlc=False, train_crop=256, fast=False,
                 compile_mode="max-autotune"):
        super().__init__(width, enc, middle, tlc, train_crop, fast)
        self.fast, self.compile_mode = fast, compile_mode
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for i, n in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[BasicBlock(c, tlc_window(tlc, train_crop, len(enc) - 1 - i), fast)
                                                 for _ in range(n)]))
        self.Convs = nn.ModuleList([nn.Conv2d(width * 2 ** (4 - i), width * 2 ** (3 - i), 1) for i in range(4)])
        self.ConvsOut = nn.ModuleList([nn.Conv2d(width * 2 ** (3 - i), 3, 3, padding=1) for i in range(3)])
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def prepare(self):
        """dbisf: derive the folded tensors of every block from the loaded weights (called after load_state_dict)."""
        from .blocks import fast as FB
        if self.intro.weight.is_meta:
            return
        for m in self.modules():
            if isinstance(m, BasicBlock):
                FB.prepare(m)

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            setattr(cfg, "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit", 64)
            object.__setattr__(self, "_compiled", torch.compile(self._fwd_padded, mode=mode, dynamic=False))

    def _fwd_padded(self, x):
        return self._decode(x)[2]

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):        # eager, also after an earlier compiled call
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        h, w = t.shape[-2:]
        x = self._pad16(t)                      # padding outside the graph: frames that pad to one size share it
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            torch.compiler.cudagraph_mark_step_begin()
            return fwd(x)[..., :h, :w].float().clone()

    def _decode(self, inp):
        skips, x, small = self.encode(inp)
        decs = []
        for conv, up, dec, skip in zip(self.Convs, self.ups, self.decoders, reversed(skips)):
            x = dec(conv(torch.cat([up(x), skip], 1)))
            decs.append(x)
        return decs, small, self.ending(x) + inp

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16")

    def forward(self, inp):
        h, w = inp.shape[-2:]
        return self._decode(self._pad16(inp))[2][..., :h, :w]

    def train_forward(self, x):
        """Training: x [B, 3, H, W] (multiple of 16) -> the authors' four outputs (1/8, 1/4, 1/2, full)."""
        decs, (x_2, x_4, x_8), out = self._decode(x)
        return [self.ConvsOut[0](decs[0]) + x_8, self.ConvsOut[1](decs[1]) + x_4,
                self.ConvsOut[2](decs[2]) + x_2, out]


UNUSED = ("conv3_2.weight", "conv3_2.bias", "gamma")     # defined in the authors' BasicBlock, never used in forward


def fold(sd):
    """The authors' state dict (key "state_dict" of deblur_model_best.pth / realdeblur_model_best.pth) -> ours:
    the same tensors, minus the unused conv3_2 and gamma of every block."""
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    return {k: v.float().contiguous() for k, v in sd.items() if not k.endswith(UNUSED)}
