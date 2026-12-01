"""Pose embedding and the decoder up-block of TSRNN_BT1 (the authors' models/new_blocks.py)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import lrelu, make_rb_stack


class PoseEmbed(nn.Module):
    """MLP (B, P) -> (B, out_ch), broadcast over the feature map by as_map()."""

    def __init__(self, P, out_ch):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(P, out_ch // 2, bias=True), lrelu(), nn.Linear(out_ch // 2, out_ch, bias=True))

    def forward(self, dp):
        return self.mlp(dp)

    def as_map(self, dp, feat):
        B, _, H, W = feat.shape
        e = self.forward(dp)
        return e.view(B, -1, 1, 1).expand(B, e.shape[1], H, W)


class UpBlock(nn.Module):
    """Bilinear x2 -> conv + LReLU -> cat skip -> conv + LReLU -> nRB residual blocks."""

    def __init__(self, Cin, Cskip, Cout, nRB):
        super().__init__()
        self.up_conv = nn.Conv2d(Cin, Cout, 3, 1, 1, bias=True)
        self.fuse = nn.Conv2d(Cout + Cskip, Cout, 3, 1, 1, bias=True)
        self.act = lrelu()
        self.blocks = make_rb_stack(Cout, nRB)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.act(self.up_conv(x))
        x = torch.cat([x, skip], dim=1)
        x = self.act(self.fuse(x))
        return self.blocks(x)
