"""The encoder of MPRNet: the shared PReLU, the shallow features of stage 1 and the stage-1 U-Net encoder. The full
network (net.py) subclasses it, so its modules keep the authors' names (shallow_feat1, stage1_encoder)."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.cab import CAB, conv
from .blocks.unet import Encoder


class MPRNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> stage-1 encoder features of the whole frame (replicate-padded to a multiple
    of 8): 96 ch at 1/1, 144 at 1/2, 192 at 1/4 (the authors run them on quarter patches; here on the whole frame)."""

    def __init__(self, in_c=3, n_feat=96, scale_unetfeats=48, kernel_size=3, reduction=4, bias=False, **_):
        super().__init__()
        self.act = act = nn.PReLU()     # one PReLU for every CAB, as the authors (its weight appears under many names)
        self.shallow_feat1 = nn.Sequential(conv(in_c, n_feat, kernel_size, bias=bias),
                                           CAB(n_feat, kernel_size, reduction, bias, act))
        self.stage1_encoder = Encoder(n_feat, kernel_size, reduction, act, bias, scale_unetfeats, csff=False)
        s = scale_unetfeats
        self.feature_info = [{"num_chs": n_feat + i * s, "reduction": 2 ** i,
                              "module": f"stage1_encoder.encoder_level{i + 1}"} for i in range(3)]
        self.mult = 8

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return self.stage1_encoder(self.shallow_feat1(x))
