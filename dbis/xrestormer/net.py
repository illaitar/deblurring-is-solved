"""The full network of X-Restormer: XRestormer (the encoder of encoder.py, then the decoder and refinement; restore()
of dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/xrestormer/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .encoder import XRestormerEncoder, stage


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class XRestormer(Restorer, XRestormerEncoder):
    """Restormer-style U-Net of blocks with channel attention (MDTA) and overlapping cross-attention (OCAB).
    forward(x [B, 3, H, W] in [0, 1]) -> the restored image (pad to 64, crop back). precision: the default of restore(),
    "fp16" (autocast) as the benchmark ran it."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(2, 4, 4, 4), num_refinement_blocks=4,
                 channel_heads=(1, 2, 4, 8), spatial_heads=(1, 2, 4, 8), overlap_ratio=(0.5, 0.5, 0.5, 0.5),
                 window_size=8, spatial_dim_head=16, bias=False, ffn_expansion_factor=2.66, LayerNorm_type="WithBias",
                 pad=64, pad_mode="replicate", precision="fp16"):
        super().__init__(inp_channels, dim, num_blocks, channel_heads, spatial_heads, overlap_ratio, window_size,
                         spatial_dim_head, bias, ffn_expansion_factor, LayerNorm_type, pad, pad_mode)

        def st(lvl, n, ch):
            return stage(n, ch, window_size, overlap_ratio[lvl], channel_heads[lvl], spatial_heads[lvl],
                         spatial_dim_head, ffn_expansion_factor, bias, LayerNorm_type)

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = st(2, num_blocks[2], dim * 4)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = st(1, num_blocks[1], dim * 2)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = st(0, num_blocks[0], dim * 2)
        self.refinement = st(0, num_refinement_blocks, dim * 2)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        self.precision = precision

    def forward(self, inp):
        h, w = inp.shape[-2:]
        x = self.check_image_size(inp)
        e1, e2, e3, lat = self.encode(x)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return (self.output(self.refinement(d1)) + x)[..., :h, :w]

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}


def fold(sd):
    """The authors' state dict (key "params" of Deblurring/net_g_latest.pth) -> the state dict of XRestormer (the same
    names, float32, without a "module." prefix)."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
