"""The full network of Concertormer: Concertormer (the encoder of encoder.py, then the decoder; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/concertormer/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.csa import CSABlock
from .encoder import ConcertormerEncoder, grid_of


class Concertormer(Restorer, ConcertormerEncoder):
    """U-Net of CSA blocks with the input image fed again at every scale. tlc: None (the authors' Concertormer, the
    attention over the whole map) or "exact" (their ConcertormerLocal: the attention on windows of grid_factor x the
    training crop's size at each scale, as their test configs run it; grid_factor 1.75 for GoPro, 2.0 for REDS, 1.25 for
    RealBlur). forward(x [B, 3, H, W] in [0, 1]) -> the restored image (the last of the authors' four outputs; the
    three coarser ones, which only the training loss uses, are made by forward_all). precision: the default of
    restore(), "fp16" as the benchmark ran it. fast (dbisf): the talking heads as depthwise or grouped convs
    (blocks/csa.py talk)."""
    kind = "image"
    train_checkpoint = ("CSABlock",)

    def __init__(self, width=48, middle_blk_num=2, ffn_expansion_factor=2, enc_blk_nums=(6, 8, 24),
                 dec_blk_nums=(24, 8, 8), enc_heads=(1, 2, 4), middle_heads=8, dec_heads=(4, 2, 1), tlc="exact",
                 train_crop=256, grid_factor=1.75, precision="fp16", fast=False, channels_last=False):
        super().__init__(3, width, middle_blk_num, ffn_expansion_factor, enc_blk_nums, enc_heads, middle_heads, tlc,
                         train_crop, grid_factor, fast)
        n = len(enc_blk_nums)
        self.ending = nn.Conv2d(width, 3, 3, padding=1, bias=True)
        self.endings = nn.ModuleList(nn.Conv2d(width * 2 ** (n - i), 3, 3, padding=1, bias=True) for i in range(n))
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        chan = width * 2 ** n
        for i, (num, head) in enumerate(zip(dec_blk_nums, dec_heads)):
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2)))
            chan //= 2
            g = grid_of(tlc, train_crop, grid_factor, n - 1 - i)
            self.decoders.append(nn.Sequential(*[CSABlock(chan, head, ffn_expansion_factor, j, cross=(j == 0), grid=g,
                                                          fast=fast, level=n - 1 - i) for j in range(num)]))
        self.precision = precision
        self.fast = fast
        self.channels_last = bool(fast and channels_last)
        self.channels_last_dw = channels_last != "nodw"      # the depthwise weights in channels_last too

    def forward_all(self, inp):
        """The authors' forward: the outputs at 1/8, 1/4, 1/2 (each from an ending conv plus the downscaled input) and
        the full-resolution output, cropped to the input's size."""
        h, w = inp.shape[-2:]
        inp = self.check_image_size(inp)
        skips, x, inps = self.encode(inp)
        decs = []
        for decoder, up, skip, end, x_in in zip(self.decoders, self.ups, skips[::-1], self.endings, inps[::-1]):
            decs.append(end(x) + x_in)
            x = decoder(torch.cat([up(x), skip], dim=1))
        decs.append((self.ending(x) + inp)[:, :, :h, :w])
        return decs

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = self.check_image_size(inp)
        if self.fast:
            if not getattr(self, "_fast_ready", False):
                self.fast_setup()
            core = getattr(self, "_compiled_core", None) or self.core
            return core(inp)[:, :, :h, :w]
        skips, x, _ = self.encode(inp)
        for decoder, up, skip in zip(self.decoders, self.ups, skips[::-1]):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return (self.ending(x) + inp)[:, :, :h, :w]

    def core(self, inp):
        """dbisf: the network on an input already padded to a multiple of 64 (what restore(compile=...) compiles, one
        graph per padded size), the output in float32."""
        if self.channels_last:
            inp = inp.contiguous(memory_format=torch.channels_last)
        fn = getattr(self, "_glue", None) or {"stem": self._stem, "down": self._down, "up": self._up, "end": self._end}
        x, inps = fn["stem"](inp)
        skips = []
        for i, (encoder, x_in) in enumerate(zip(self.encoders, inps)):
            x = encoder(x)
            skips.append(x)
            x = fn["down"](i, x, x_in)
        x = self.middle_blks(x)
        for i, (decoder, skip) in enumerate(zip(self.decoders, skips[::-1])):
            x = decoder(fn["up"](i, x, skip))
        return fn["end"](x, inp)

    # the pieces of core() between the blocks (compiled with the blocks by compile_blocks)
    def _stem(self, inp):
        return self.intro(inp), [F.interpolate(inp, scale_factor=0.5 ** (i + 1), mode="bilinear")
                                 for i in range(len(self.intros))]

    def _down(self, i, x, x_in):
        return torch.cat([self.downs[i](x), self.intros[i](x_in)], dim=1)

    def _up(self, i, x, skip):
        return torch.cat([self.ups[i](x), skip], dim=1)

    def _end(self, x, inp):
        return self.ending(x).float() + inp

    @torch.no_grad()
    def fast_setup(self):
        """dbisf: fold the LayerNorms into the input convs of every block (CSABlock.fast_setup), once the weights are
        loaded; with channels_last the conv weights in that memory format too (the same values)."""
        for m in self.modules():
            if isinstance(m, CSABlock):
                m.fast_setup()
        if self.channels_last:
            for m in self.modules():
                if isinstance(m, nn.Conv2d) and (m.groups == 1 or self.channels_last_dw):
                    m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        object.__setattr__(self, "_fast_ready", True)

    def compile_blocks(self, mode="default"):
        """dbisf: torch.compile every CSA block on its own (the whole forward takes over 20 minutes to compile; blocks
        of the same level and kind share their compiled code through the inductor caches). The convs between the
        stages stay eager."""
        if getattr(self, "_blocks_compiled", None) == mode:
            return
        import torch._dynamo.config as cfg
        key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
        setattr(cfg, key, max(getattr(cfg, key), 64))
        if hasattr(cfg, "accumulated_recompile_limit"):
            cfg.accumulated_recompile_limit = max(cfg.accumulated_recompile_limit, 4096)
        self.fast_setup()
        for m in self.modules():
            if isinstance(m, CSABlock):
                m.compile(mode=mode, dynamic=False)
        object.__setattr__(self, "_glue", {k: torch.compile(f, mode=mode, dynamic=False) for k, f in
                                           {"stem": self._stem, "down": self._down, "up": self._up,
                                            "end": self._end}.items()})
        object.__setattr__(self, "_blocks_compiled", mode)

    def _compile(self, mode):
        if not self.fast:
            return super()._compile(mode)
        self.compile_blocks(mode)

    def train_forward(self, x):
        """Training (dbis/train.py): the full-resolution output (the authors' loss also takes the three coarser ones,
        forward_all)."""
        return self(x)

    def _run_images(self, t, o):
        self.prepare(*t.shape[-2:], t.device)          # masks outside the compiled graph
        return super()._run_images(t, o)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def _check(self, o):
        if any(getattr(m, "grid", None) for m in self.modules()) and o["batch"] != 1:
            raise ValueError("Concertormer with TLC windows restores one frame per call (batch 1), as the authors' code")


def fold(sd):
    """The authors' state dict (key "params" of Concertormer.pth, Concertormer_lite.pth, REDS.pth, RealJ.pth,
    RealR.pth) -> the state dict of Concertormer (the same names, float32; without a "module." prefix)."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
