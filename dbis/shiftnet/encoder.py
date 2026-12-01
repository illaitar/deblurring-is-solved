"""The per-frame first half of Shift-Net+: feat_extract and the five refinement U-Nets of stage 0 (orb1..orb5) with
conv_trans. The full network (net.py, ShiftNetPlus) subclasses it, so its weights keep the authors' names."""
import torch.nn as nn

from .blocks.layers import CAB, conv
from .blocks.unet import TFR_UNet


class ShiftNetPlusEncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1]) -> [x0 (n, 24, h, w) shallow features, stage-0 features (n, 24, h, w),
    conv_trans of them (n, 24, h, w), the input of the temporal U-Net]. Frames are independent here."""

    def __init__(self, n_feats0=24, **_):
        super().__init__()
        self.n_feats0 = n_feats0
        self.feat_extract = nn.Sequential(nn.Conv2d(3, n_feats0, 3, 1, 1), CAB(n_feats0, 3, 4, bias=False, act=nn.PReLU()))
        self.conv_trans = conv(n_feats0, n_feats0, 3, bias=True)
        for name in ("orb1", "orb2", "orb3", "orb4", "orb5"):
            setattr(self, name, TFR_UNet(n_feats0, act=nn.PReLU()))
        self.feature_info = [{"num_chs": n_feats0, "reduction": 1, "module": "feat_extract"},
                             {"num_chs": n_feats0, "reduction": 1, "module": "orb5 (+ shortcut)"},
                             {"num_chs": n_feats0, "reduction": 1, "module": "conv_trans"}]

    def stage0(self, x0):
        x = x0
        for name in ("orb1", "orb2", "orb3", "orb4", "orb5"):
            x = getattr(self, name)(x)
        res0 = x + x0
        return res0, self.conv_trans(res0)

    def encode(self, x):
        x0 = self.feat_extract(x)
        return [x0, *self.stage0(x0)]

    def forward(self, x):
        return self.encode(x)
