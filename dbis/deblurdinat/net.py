"""The full network of DeblurDiNAT-L (NADeblurPlus in the authors' models/DeblurDiNATL.py) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import LGFF, TransBlock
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
        hx = self.up3_2(self.de_trans_level3(x))
        hx = self.de_trans_level2(self.fusion_level2(torch.cat((hx, r2), 1)))
        hx = self.up2_1(hx)
        hx = self.de_trans_level1(self.fusion_level1(torch.cat((hx, r1), 1)))
        return self.output(self.refinement(hx))


class DeblurDiNAT(Restorer, DeblurDiNATEncoder):
    """DeblurDiNAT-L. forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W]: replicate-pad to a multiple of 4 (benchmark
    adapter), x - 0.5 in, + 0.5 out (predict_GoPro_test_results.py), no clamp. Defaults of restore: whole frame, fp32."""
    kind = "image"
    train_checkpoint = ("TransBlock",)

    def __init__(self, dim=64, num_blocks=(6, 12, 18), num_heads=(2, 4, 8), kernel=7, ffn_expansion_factor=1,
                 bias=False):
        super().__init__(dim, ffn_expansion_factor, bias)
        self.decoder = Decoder(dim, num_blocks, kernel, num_heads, bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") - 0.5
        f1, f2, hx = self.encode(x)
        return (self.decoder(hx, f1, f2) + x + 0.5)[..., :h, :w]


def fold(sd):
    """DeblurDiNATL.pth (nn.DataParallel, 'module.' keys) -> our state dict: strip the prefix; the unused
    parameter-free modules (pool, sigmoid) have no weights, so names match one to one."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
