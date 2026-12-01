"""The full network of DMPHN-1-2-4 (restore() of dbis/restore.py) and fold() (the authors' six checkpoint files -> the
state dict of DMPHN). See dbis/dmphn/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as fastpath
from .blocks.coder import Decoder
from .encoder import DMPHNEncoder


class DMPHN(Restorer, DMPHNEncoder):
    """Deep multi-patch hierarchical network, 1-2-4 patches (DMPHN_1_2_4_test.py of the authors).
    forward(x [B, 3, H, W] in [0, 1]): replicate-padded to a multiple of 8 (as the benchmark adapter pads), input - 0.5,
    output + 0.5, cropped back. Defaults of restore: whole frame, one frame per call, float32.

    fast=True (dbisf): the same weights through blocks/fast.py (the patches of a level as one batch, weights prepared
    once per precision in channels_last, Triton 3x3 convs with fused epilogues in float16; inference only). Defaults of
    restore: whole frame, float16 (the benchmark's precision). fast_opts: options of fastpath.FastWeights."""
    kind = "image"
    train_checkpoint = ("Encoder", "Decoder")

    def __init__(self, fast=False, fast_opts=None):
        super().__init__()
        self.decoder_lv1, self.decoder_lv2, self.decoder_lv3 = Decoder(), Decoder(), Decoder()
        self.fast = fast
        self.fast_opts = dict(fast_opts or {})

    def _defaults(self):
        d = super()._defaults()
        return dict(d, precision="fp16") if self.fast else d

    def prepare_fast(self, dtype=torch.float16):
        """dbisf: make the weights of blocks/fast.py for `dtype` on the network's device (done on the first forward
        otherwise; call it before torch.compile so the compiled forward has no graph break)."""
        name = "fast_" + str(dtype).split(".")[-1]
        if getattr(self, name, None) is None:
            self.add_module(name, fastpath.FastWeights(self, dtype, **self.fast_opts))
        return getattr(self, name)

    def _fast_weights(self, x):
        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else torch.float32
        fw = getattr(self, "fast_" + str(dt).split(".")[-1], None)
        return fw if fw is not None else self.prepare_fast(dt)

    def _compile(self, mode):
        if self.fast:                 # the weights first: no graph break in the compiled forward
            self.prepare_fast(torch.float16)
            self.prepare_fast(torch.float32)
        super()._compile(mode)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = F.pad(inp, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") - 0.5
        if self.fast:
            return (fastpath.forward(self._fast_weights(x), x) + 0.5)[..., :h, :w]
        top, bot, f3t, f3b = self._lv3(x)
        f3 = torch.cat((f3t, f3b), 2)
        r3t, r3b = self.decoder_lv3(f3t), self.decoder_lv3(f3b)
        f2 = torch.cat((self.encoder_lv2(top + r3t), self.encoder_lv2(bot + r3b)), 2) + f3
        r2 = self.decoder_lv2(f2)
        f1 = self.encoder_lv1(x + r2) + f2
        return (self.decoder_lv1(f1) + 0.5)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


ORDER = ("encoder_lv1", "encoder_lv2", "encoder_lv3", "decoder_lv1", "decoder_lv2", "decoder_lv3")


def fold(*sds):
    """The six state dicts in the order of ORDER (encoder_lv1.pkl, ..., decoder_lv3.pkl: the source file and its
    "extra" files in registry.json) -> one state dict with the module prefixes. No tensor changes."""
    if len(sds) != len(ORDER):
        raise ValueError(f"DMPHN fold takes {len(ORDER)} state dicts ({', '.join(ORDER)}), got {len(sds)}")
    out = {}
    for name, sd in zip(ORDER, sds):
        for k, v in sd.items():
            k = k[len("module."):] if k.startswith("module.") else k
            out[f"{name}.{k}"] = v.float().contiguous()
    return out
