"""The full SwinIR network of DCPT (SwinIR backbone of "Universal Image Restoration Pre-training via Degradation
Classification", ICLR 2025): SwinIR (restore() of dbis/restore.py) and fold(). See dbis/swinir/__init__.py."""
import torch.nn as nn

from ..restore import Restorer
from .blocks.rstb import RSTB, to_map
from .encoder import SwinIREncoder


class SwinIR(Restorer, SwinIREncoder):
    """SwinIR for restoration at scale 1 (upsampler ''), as DCPT uses it: embed 180, six RSTBs of six blocks, six heads,
    window 8, MLP ratio 2, img_range 1; no relative position bias and no shift mask (as in the authors' code).
    forward(x [B, 3, H, W] in [0, 1]) replicate-pads to a multiple of 8 (the benchmark adapter's padding; the authors'
    test pads with reflect) and crops back. restore() defaults: whole frame, batch 1, fp32 (fp16 overflows)."""
    kind = "image"
    train_checkpoint = ("SwinTransformerBlock",)

    def __init__(self, embed_dim=180, depths=(6, 6, 6, 6, 6, 6), num_heads=(6, 6, 6, 6, 6, 6), window_size=8,
                 mlp_ratio=2.0):
        super().__init__(embed_dim, depths, num_heads, window_size, mlp_ratio)
        for i in range(self.num_layers // 2):
            setattr(self, f"decode_layers{i}", RSTB(embed_dim, depths[i + 3], num_heads[i + 3], window_size, mlp_ratio))
        self.norm = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.conv_last = nn.Conv2d(embed_dim, 3, 3, 1, 1)

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = self.pad(inp)
        mean = self.mean(x)
        x = x - mean
        x_first = self.conv_first(x)
        x_size = (x_first.shape[2], x_first.shape[3])
        t = self.encode(x_first)
        for i in range(self.num_layers // 2):
            t = getattr(self, f"decode_layers{i}")(t, x_size)
        res = self.conv_after_body(to_map(self.norm(t), x_size)) + x_first
        x = x + self.conv_last(res)
        return (x + mean)[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params_ema" of dcpt_swinir_5d.pth) -> ours: the same names, float32."""
    return {k: v.float().contiguous() for k, v in sd.items()}
