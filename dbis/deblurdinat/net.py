"""The full network of DeblurDiNAT-L (NADeblurPlus in the authors' models/DeblurDiNATL.py) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import LGFF, LayerNorm, NeighborhoodAttention2D, TransBlock
from .encoder import DeblurDiNATEncoder


def _stage(dim, heads, kernel, dil, n, bias):
    return nn.Sequential(*[TransBlock(dim, heads, kernel, d, 1, bias) for _ in range(n // 2) for d in (1, dil)])


class Decoder(nn.Module):
    """Embeddings_output of the authors: transformer levels 1/4, 1/2, 1/1 with dilations 9, 18, 36, refinement."""

    def __init__(self, dim, num_blocks, kernel, heads, bias):
        super().__init__()
        self.activation = nn.LeakyReLU(0.2, True)
        self.de_trans_level3 = _stage(dim * 4, heads[2], kernel, 9, num_blocks[2], bias)
        self.up3_2 = nn.Sequential(nn.ConvTranspose2d(dim * 4, dim * 2, 4, stride=2, padding=1, bias=bias),
                                   nn.LeakyReLU(0.2, True))
        self.fusion_level2 = LGFF(dim * 4, dim * 2, 1, bias)
        self.de_trans_level2 = _stage(dim * 2, heads[1], kernel, 18, num_blocks[1], bias)
        self.up2_1 = nn.Sequential(nn.ConvTranspose2d(dim * 2, dim, 4, stride=2, padding=1, bias=bias),
                                   nn.LeakyReLU(0.2, True))
        self.fusion_level1 = LGFF(dim * 2, dim, 1, bias)
        self.de_trans_level1 = _stage(dim, heads[0], kernel, 36, num_blocks[0], bias)
        self.refinement = _stage(dim, heads[0], kernel, 36, num_blocks[0], bias)
        self.output = nn.Sequential(nn.Conv2d(dim, 3, 3, padding=1, bias=bias), nn.LeakyReLU(0.2, True))

    def forward(self, x, r1, r2):
        if getattr(self, "fast_bhwc", False):
            return self.forward_fast(x, r1, r2)
        hx = self.up3_2(self.de_trans_level3(x))
        hx = self.de_trans_level2(self.fusion_level2(torch.cat((hx, r2), 1)))
        hx = self.up2_1(hx)
        hx = self.de_trans_level1(self.fusion_level1(torch.cat((hx, r1), 1)))
        return self.output(self.refinement(hx))

    @staticmethod
    def _stage(stage, x):
        """dbisf: a stage of TransBlocks on the [B, H, W, C] view of x (free with channels_last)."""
        x = x.permute(0, 2, 3, 1)
        for blk in stage:
            x = blk.forward_bhwc(x)
        return x.permute(0, 3, 1, 2)

    def forward_fast(self, x, r1, r2):
        hx = self.up3_2(self._stage(self.de_trans_level3, x))
        hx = self._stage(self.de_trans_level2, self.fusion_level2(torch.cat((hx, r2), 1)))
        hx = self.up2_1(hx)
        hx = self._stage(self.de_trans_level1, self.fusion_level1(torch.cat((hx, r1), 1)))
        return self.output(self._stage(self.refinement, hx))


class DeblurDiNAT(Restorer, DeblurDiNATEncoder):
    """DeblurDiNAT-L. forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W]: replicate-pad to a multiple of 4 (benchmark
    adapter), x - 0.5 in, + 0.5 out (predict_GoPro_test_results.py), no clamp. Defaults of restore: whole frame, fp32."""
    kind = "image"
    train_checkpoint = ("TransBlock",)

    def __init__(self, dim=64, num_blocks=(6, 12, 18), num_heads=(2, 4, 8), kernel=7, ffn_expansion_factor=1,
                 bias=False, precision="fp32", fast=False, chunk=65536, channels_last=False,
                 bhwc=False):
        super().__init__(dim, ffn_expansion_factor, bias)
        self.decoder = Decoder(dim, num_blocks, kernel, num_heads, bias)
        self.precision = precision
        self.fast = fast                    # dbisf: True (gather attention, blocks/fastna.py) or "triton" (fused
        if self.fast:                       # kernel, blocks/na_triton.py); F.layer_norm
            for m in self.modules():
                if isinstance(m, LayerNorm):
                    m.fast = True
                if isinstance(m, NeighborhoodAttention2D):
                    m.fast = fast
                    m.chunk = chunk         # eager only: queries per gather pass
        self.channels_last = bool(fast and channels_last)   # dbisf: input and conv weights in channels_last
        self.decoder.fast_bhwc = bool(fast and bhwc)           # dbisf: TransBlocks on [B, H, W, C]

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") - 0.5
        if self.channels_last:
            self._cl_weights()
            x = x.contiguous(memory_format=torch.channels_last)
        f1, f2, hx = self.encode(x)
        return (self.decoder(hx, f1, f2) + x + 0.5)[..., :h, :w]

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def _cl_weights(self):
        """dbisf channels_last: the conv weights in that memory format (the same values), once."""
        if torch.compiler.is_compiling() or getattr(self, "_cl_done", False):
            return
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
        object.__setattr__(self, "_cl_done", True)

    def prepare(self, h, w, device):
        """dbisf: build the attention indices of every level for an h x w input before a compiled call, so the
        compiled graph reads them instead of computing them."""
        if not self.fast:
            return
        if self.channels_last:
            self._cl_weights()
        from .blocks.fastna import flat_index, tables
        H, W = h + (-h % self.mult), w + (-w % self.mult)
        d = self.decoder
        for stage, s in ((d.de_trans_level3, 4), (d.de_trans_level2, 2), (d.de_trans_level1, 1), (d.refinement, 1)):
            for blk in stage:
                na = blk.na2d
                ws = na.window_size
                hw = (max(H // s, ws), max(W // s, ws), na.kernel_size, na.dilation, device)
                tables(*hw) if self.fast == "triton" else flat_index(*hw)

    def _run_images(self, t, o):
        self.prepare(*t.shape[-2:], t.device)
        return super()._run_images(t, o)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            import torch._dynamo.config as cfg
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}


def fold(sd):
    """DeblurDiNATL.pth (nn.DataParallel, 'module.' keys) -> our state dict: strip the prefix; the unused
    parameter-free modules (pool, sigmoid) have no weights, so names match one to one."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
