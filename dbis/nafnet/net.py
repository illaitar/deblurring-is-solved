"""The full network of NAFNet: NAFNet (the encoder of encoder.py, then the decoder; restore() of dbis/restore.py) and
fold() (the authors' checkpoint -> the state dict of NAFNet). See dbis/nafnet/__init__.py."""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.nafblock import Block
from .encoder import NAFNetEncoder, tlc_window


class NAFNet(Restorer, NAFNetEncoder):
    """U-Net of NAFBlocks (its first half: NAFNetEncoder). Defaults: NAFNet-64 of the GoPro release (enc 1, 1, 1, 28; middle 1; dec 1, 1, 1, 1).
    tlc: None (plain NAFNet), "exact" (dbis, the authors' test configuration) or "fast" (dbisf).
    layout: "nchw" (dbis, dbisf-NAFNet-64, dbisf-NAFNet, dbisf-NAFNet32) or "nhwc" (dbisf-NAFNet32plain,
    dbisf-NAFNet64plain: the blocks on channels-last token maps, 1x1 convs as matrix products; the same weights).
    dbisf: the plan of the dbisf models of 01.12 (all but dbisf-NAFNet-64): restore() in float16 autocast by default
    (as their quality was measured) and torch.compile with inductor freezing.
    restore(frames, ...) is the inference call (dbis/restore.py); forward(x) takes [B, 3, H, W] in [0, 1], any H, W
    (zero-padded to a multiple of 16 inside, as the authors do). Defaults of restore: the whole frame, one frame per
    call, float32 (as the quality of dbis and dbisf-NAFNet-64 was measured; dbisf=True: float16)."""
    kind = "image"
    train_checkpoint = ("Block",)          # blocks recomputed in the backward pass with activation checkpointing (train.py)

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, dec=(1, 1, 1, 1), tlc=None, train_crop=256, pad="zero",
                 layout="nchw", dbisf=False, tlc_cell=8):
        super().__init__(width, enc, middle, tlc, train_crop)      # intro, encoders, downs, middle_blks (encoder.py)
        fast = tlc == "fast"
        self.ups, self.decoders = nn.ModuleList(), nn.ModuleList()
        c = width * 2 ** len(enc)
        for i, n in enumerate(dec):
            self.ups.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c //= 2
            self.decoders.append(nn.Sequential(*[Block(c, tlc_window(tlc, train_crop, len(enc) - 1 - i), fast)
                                                 for _ in range(n)]))
        self.ending = nn.Conv2d(width, 3, 3, padding=1)
        self.pad = pad        # "zero" (the authors' NAFNet) or "replicate" (DCPT's NAFNetBaseline as the benchmark pads it)
        if layout not in ("nchw", "nhwc"):
            raise ValueError(f"layout: 'nchw' or 'nhwc', not {layout!r}")
        self.layout = layout
        self.dbisf = dbisf
        if tlc_cell != 8:                  # the largest cell of the fast TLC (dbisf-NAFNet-64: 8)
            for m in self.modules():
                if isinstance(m, Block):
                    m.rmax = tlc_cell

    def _defaults(self):
        d = super()._defaults()
        if self.dbisf:
            d["precision"] = "fp16"
        return d

    def _run_images(self, t, o):
        """dbisf=True: a frame whose float16 output is not finite (an activation beyond the float16 range, which happens
        only outside the training data) is run again in float32, eager, as dbisf-BSSTNet does with its patches."""
        y = super()._run_images(t, o)
        if self.dbisf and o["precision"] == "fp16":
            bad = ~torch.isfinite(y).flatten(1).all(1)
            if bad.any():
                y[bad] = self.forward(t[bad]).float()
        return y

    def _compile(self, mode):
        """dbisf=True: compiled with inductor freezing (the weights become constants: their float16 casts and layouts
        are made once at compilation instead of in every call)."""
        if not self.dbisf:
            return super()._compile(mode)
        if getattr(self, "_compiled", None) is None:
            import torch._inductor.config as icfg
            f = torch.compile(self.forward, mode=mode, dynamic=False)

            def frozen(x):
                with icfg.patch(freezing=True):
                    return f(x)
            object.__setattr__(self, "_compiled", frozen)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        p = (0, -w % self.mult, 0, -h % self.mult)
        inp = F.pad(inp, p) if self.pad == "zero" or not any(p) else F.pad(inp, p, mode="replicate")
        if self.layout == "nhwc":
            return self._forward_tokens(inp)[..., :h, :w]
        *skips, x = self.encode(inp)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = dec(up(x) + skip)
        return (self.ending(x) + inp)[..., :h, :w]

    def _forward_tokens(self, inp):
        """forward() with the blocks on channels-last token maps [B, H, W, C]; the strided, transposed and 3x3 convs
        run on the channels-last NCHW view of the same memory."""
        def blocks(seq, t):
            for blk in seq:
                t = blk.tokens(t)
            return t

        nchw, nhwc = (lambda t: t.permute(0, 3, 1, 2)), (lambda t: t.permute(0, 2, 3, 1))
        t = nhwc(self.intro(inp.contiguous(memory_format=torch.channels_last)))
        skips = []
        for enc, down in zip(self.encoders, self.downs):
            t = blocks(enc, t)
            skips.append(t)
            t = nhwc(down(nchw(t)))
        t = blocks(self.middle_blks, t)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            t = blocks(dec, nhwc(up(nchw(t)).contiguous(memory_format=torch.channels_last)) + skip)
        return self.ending(nchw(t)) + inp

    def train_forward(self, x):
        """Training (dbis/train.py): x [B, 3, H, W] -> [B, 3, H, W]. At the training crop the TLC window covers the
        whole map, so the channel attention is the global one of plain NAFNet, as the authors train it."""
        return self(x)


def fold(sd):
    """The authors' state dict (key "params" of NAFNet-GoPro-width64.pth / -width32 / -REDS-width64, or "params_ema" of
    DCPT's dcpt_nafnet_5d.pth, whose decoders are named decoder{i}) -> the state dict of NAFNet above.
    Computed in float64, stored as float32."""
    sd = {re.sub(r"^decoder(?=[0-9])", "decoders.", k): v.double() for k, v in sd.items()}   # DCPT: decoder{i}.
    out, used = {}, set()
    for p in sorted({k[:-len("norm1.weight")] for k in sd if k.endswith("norm1.weight")}):
        for nm, conv in (("norm1", "conv1"), ("norm2", "conv4")):
            g, b = sd[f"{p}{nm}.weight"], sd[f"{p}{nm}.bias"]
            w, c = sd[f"{p}{conv}.weight"], sd[f"{p}{conv}.bias"]
            out[f"{p}{conv}.weight"] = w * g.view(1, -1, 1, 1)
            out[f"{p}{conv}.bias"] = c + w[:, :, 0, 0] @ b
            used |= {f"{p}{nm}.weight", f"{p}{nm}.bias", f"{p}{conv}.weight", f"{p}{conv}.bias"}
        for sc, conv in (("beta", "conv3"), ("gamma", "conv5")):
            s = sd[f"{p}{sc}"].reshape(-1)
            out[f"{p}{conv}.weight"] = sd[f"{p}{conv}.weight"] * s.view(-1, 1, 1, 1)
            out[f"{p}{conv}.bias"] = sd[f"{p}{conv}.bias"] * s
            used |= {f"{p}{sc}", f"{p}{conv}.weight", f"{p}{conv}.bias"}
        for t in ("weight", "bias"):
            out[f"{p}sca.{t}"] = sd[f"{p}sca.1.{t}"]
            used.add(f"{p}sca.1.{t}")
    for k, v in sd.items():
        if k not in used:
            out[k] = v
    return {k: v.float().contiguous() for k, v in out.items()}
