"""The full network of StarIR and fold(). See dbis/starir/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.resize import Fuse, Upsample
from .blocks.starblock import StarBlock
from .encoder import StarIREncoder


class StarIR(Restorer, StarIREncoder):
    """StarIR U-Net (GoPro release: dim 48, blocks 7, 8, 15, refinement 4, FFN x3). basesize None (plain, global
    pooling) or 95 (the authors' GoPro evaluation, TLC-like local pooling). forward(x [B, 3, H, W] in [0, 1]) pads to
    a multiple of 32 (pad="replicate": the benchmark protocol; "reflect": the authors' test script) and crops back.
    Defaults of restore: whole frame, batch 1, fp16 autocast (the benchmark's precision for both rows).

    fast=True (dbisf-StarIR, dbisf-StarIR-TLC): the same weights and state dict; every block takes the path of
    blocks/fast.py (patch FFT filters as 64 x 64 matrix products, folded norms, float16 weight copies made once when
    the weights are loaded); cells=True takes the TLC window mean on a cell map. restore(compile=...) compiles the
    whole forward."""
    kind = "image"
    train_checkpoint = ("StarBlock",)

    def __init__(self, dim=48, num_blocks=(7, 8, 15), num_refinement_blocks=4, ffn_expansion_factor=3, bias=False,
                 basesize=None, pad="replicate", precision="fp16", fast=False, cells=False, channels_last=False):
        super().__init__(dim, num_blocks, ffn_expansion_factor, bias, basesize, fast=fast, cells=cells)

        def blk(c):
            return StarBlock(c, ffn_expansion_factor, bias, basesize=basesize, fast=fast, cells=cells)
        self.pad, self.precision = pad, precision
        self.fast, self.channels_last = fast, channels_last
        self.decoder_level3 = nn.Sequential(*[blk(dim * 4) for _ in range(num_blocks[2])])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)   # in the checkpoint, unused by forward
        self.decoder_level2 = nn.Sequential(*[blk(dim * 2) for _ in range(num_blocks[1])])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(*[blk(dim) for _ in range(num_blocks[0])])
        self.refinement = nn.Sequential(*[blk(dim) for _ in range(num_refinement_blocks)])
        self.fuse2 = Fuse(dim * 2)
        self.fuse1 = Fuse(dim)
        self.output = nn.Conv2d(dim, 3, 3, 1, 1, bias=bias)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare_fast())

    @torch.no_grad()
    def prepare_fast(self):
        """The derived tensors of the fast path (called after load_state_dict; again after changing the weights)."""
        for m in self.modules():
            if isinstance(m, StarBlock):
                m.prepare_fast()

    def forward(self, inp):
        h, w = inp.shape[-2:]
        ph, pw = -h % self.mult, -w % self.mult
        if ph or pw:
            inp = F.pad(inp, (0, pw, 0, ph), mode=self.pad)
        if self.channels_last:
            inp = inp.contiguous(memory_format=torch.channels_last)
        e1, e2, e3 = self.encode(inp)
        d2 = self.decoder_level2(self.fuse2(self.up3_2(self.decoder_level3(e3)), e2))
        d1 = self.decoder_level1(self.fuse1(self.up2_1(d2), e1))
        return (self.output(self.refinement(d1)) + inp)[..., :h, :w]

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}


def fold(sd):
    """The authors' state dict (key "params" of StarIR-GOPRO.pth) -> ours: the same names, float32."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
