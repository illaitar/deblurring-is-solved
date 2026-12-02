"""The full network of Stripformer (encoder.py, then the decoder; restore() of dbis/restore.py) and fold() (the
authors' checkpoint -> the state dict of Stripformer). See dbis/stripformer/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.embeddings import Embeddings_output
from .encoder import StripformerEncoder, pad_replicate


class Stripformer(Restorer, StripformerEncoder):
    """Stripformer (one size, 19.7 M parameters). forward(x): [B, 3, H, W] in [0, 1] -> [B, 3, H, W]; inside x - 0.5
    (the authors' predict scripts), replicate pad to a multiple of 4 (the benchmark adapter; 1280x720 needs none),
    the network with its global residual, + 0.5, crop back. Defaults of restore: the whole frame, fp16 autocast (the benchmark preset).
    fast=True (dbisf): the same weights and state dict, run on channels-last token maps with the LayerNorms and the
    q/k/v projections folded into one matrix per block, flash attention inside the strips, float16 copies of the
    weights (blocks/fast.py); restore() compiles it by default (torch.compile, mode compile_mode)."""
    kind = "image"
    train_checkpoint = ("Intra_SA", "Inter_SA")

    def __init__(self, dim=320, head_num=5, depth=12, fast=False, compile_mode="max-autotune"):
        super().__init__(dim, head_num, depth)
        self.decoder = Embeddings_output()
        self.fast, self.compile_mode = fast, compile_mode
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def forward(self, inp):
        return self._forward_fast(inp) if self.fast else self._forward_plain(inp)

    def _forward_plain(self, inp):
        h, w = inp.shape[-2:]
        x = pad_replicate(inp - 0.5, self.mult)
        r1, r2, hx = self.encode(x)
        return (self.decoder(hx, r1, r2) + x + 0.5)[..., :h, :w]

    def _defaults(self):
        # the benchmark (fastbl.py / nb_special.py) chose fp16 autocast for both GoPro rows (equal PSNR on 20 frames)
        return dict(super()._defaults(), precision="fp16")

    def train_forward(self, x):
        return self._forward_plain(x)

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast tensors from the loaded weights (called after load_state_dict)."""
        FB.prepare(self)

    def _forward_fast(self, inp):
        h, w = inp.shape[-2:]
        dev = inp.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        with torch.autocast(dev, enabled=False):
            x = pad_replicate(inp.float() - 0.5, self.mult)
            t, r1, r2 = FB.encoder(self.encoder, x.to(dt).contiguous(memory_format=torch.channels_last), dt)
            for i in range(1, self.depth + 1):
                t = FB.block(getattr(self, f"Trans_block_{i}"), t, dt)
            y = FB.decoder(self.decoder, t, r1, r2, dt).float() + x + 0.5
            return y[..., :h, :w].contiguous()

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
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            if fwd is None or not getattr(self, "_use_compiled", True):   # eager, also after an earlier compiled call
                return self.forward(t).float()
            h, w = t.shape[-2:]
            t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
            torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs (mode max-autotune): the output is copied out
            return fwd(t)[..., :h, :w].float().clone()


def fold(sd):
    """The authors' checkpoint (a plain state dict with "module." prefixes, or ID-Blau's {"model_state": ...}) -> our
    state dict: the names are unchanged and nothing is folded."""
    if "model_state" in sd:
        sd = sd["model_state"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
