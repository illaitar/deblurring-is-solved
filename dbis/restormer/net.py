"""The full Restormer: RestormerEncoder, then the decoder and refinement; fold() maps the authors' checkpoints
(Restormer, ID-Blau, DCPT) to its state dict. See dbis/restormer/__init__.py."""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.resize import Upsample
from .blocks.transformer import TransformerBlock
from .encoder import RestormerEncoder, stage


class Restormer(Restorer, RestormerEncoder):
    """Restormer (dim 48, blocks 4/6/6/8, refinement 4, heads 1/2/4/8). forward(x): [B, 3, H, W] in [0, 1], any H, W
    (replicate-padded to a multiple of 8 and cropped back, as the benchmark adapter). centered=True: ID-Blau's input
    normalisation (the network sees x - 0.5 and its output is shifted back by + 0.5).
    Benchmark preset: whole frame, fp16 autocast (the leaderboard runs' meta.json).
    fast=True (dbisf): the same weights and state dict, run on channels-last token maps with the LayerNorms folded into
    the next 1x1 convs, GDFN's hidden width padded to a multiple of 8, MDTA as one Gram matrix and one product per
    block (blocks/fast.py); restore() compiles it by default (torch.compile, mode "max-autotune")."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, dim=48, num_blocks=(4, 6, 6, 8), num_refinement_blocks=4, heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2.66, bias=False, bias_free=False, eps=1e-5, attn="softmax", centered=False,
                 precision="fp16", fast=False, compile_mode="max-autotune"):
        super().__init__(dim, num_blocks, heads, ffn_expansion_factor, bias, bias_free, eps, attn)
        a = (ffn_expansion_factor, bias, bias_free, eps, attn)
        self.centered, self.precision, self.fast, self.compile_mode = centered, precision, fast, compile_mode
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = stage(dim * 4, heads[2], num_blocks[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = stage(dim * 2, heads[1], num_blocks[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = stage(dim * 2, heads[0], num_blocks[0], *a)
        self.refinement = stage(dim * 2, heads[0], num_refinement_blocks, *a)
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=bias)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast matrices of every block from the loaded weights (called after load_state_dict)."""
        for m in self.modules():
            if isinstance(m, TransformerBlock):
                FB.prepare(m)

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))    # this call: the compiled graph or eager
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size (RealBlur has many)
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):       # eager, also after an earlier compiled call
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        # the replicate padding to a multiple of 8 done here (the forward then pads nothing), so that frames of nearly
        # the same size (RealBlur) share one compiled graph
        h, w = t.shape[-2:]
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs (mode max-autotune): the output is copied out
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def _forward_fast(self, x):
        h, w = x.shape[-2:]
        dev = x.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        with torch.autocast(dev, enabled=False):
            x = x.float()
            if self.centered:
                x = x - 0.5
            x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
            t = FB.conv_nhwc(self.patch_embed.proj, x.to(dt).permute(0, 2, 3, 1).contiguous(), dt)
            e1 = FB.stage_forward(self.encoder_level1, t, dt)
            e2 = FB.stage_forward(self.encoder_level2, FB.down(self.down1_2, e1, dt), dt)
            e3 = FB.stage_forward(self.encoder_level3, FB.down(self.down2_3, e2, dt), dt)
            lat = FB.stage_forward(self.latent, FB.down(self.down3_4, e3, dt), dt)
            d3 = FB.linear_nhwc(self.reduce_chan_level3, torch.cat([FB.up(self.up4_3, lat, dt), e3], -1), dt)
            d3 = FB.stage_forward(self.decoder_level3, d3, dt)
            d2 = FB.linear_nhwc(self.reduce_chan_level2, torch.cat([FB.up(self.up3_2, d3, dt), e2], -1), dt)
            d2 = FB.stage_forward(self.decoder_level2, d2, dt)
            d1 = FB.stage_forward(self.decoder_level1, torch.cat([FB.up(self.up2_1, d2, dt), e1], -1), dt)
            r = FB.stage_forward(self.refinement, d1, dt)
            y = FB.conv_nhwc(self.output, r, dt).permute(0, 3, 1, 2).float() + x
            y = y[..., :h, :w].contiguous()
            return y + 0.5 if self.centered else y

    def forward(self, x):
        return self._forward_fast(x) if self.fast else self._forward_plain(x)

    def _forward_plain(self, x):
        h, w = x.shape[-2:]
        if self.centered:
            x = x - 0.5
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        e1, e2, e3, lat = self.encode(x)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        y = (self.output(self.refinement(d1)) + x)[..., :h, :w]
        return y + 0.5 if self.centered else y

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike: the fast matrices are derived from
        the weights and do not carry gradients."""
        return self._forward_plain(x)


_SEQ = re.compile(r"^(encoder_level\d|latent|decoder_level\d|refinement)\.body\.")


def fold(sd):
    """The authors' state dict -> ours. Restormer and ID-Blau keys are already ours; DCPT wraps every level in a
    SequentialTransformerBlock (".body."), and every LayerNorm keeps its weights in ".body.": both are dropped here. No arithmetic: tensors are copied as they are."""
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    sd = {_SEQ.sub(r"\1.", k): v for k, v in sd.items()}
    return {k.replace("norm1.body.", "norm1.").replace("norm2.body.", "norm2."): v.float().contiguous()
            for k, v in sd.items()}
