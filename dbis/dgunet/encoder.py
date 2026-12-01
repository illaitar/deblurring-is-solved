"""The encoder of DGUNet: stage 1 up to its U-Net bottleneck (gradient step phi_0 / phit_0 / r0, shallow_feat1,
stage1_encoder). The full networks (net.py: DGUNet, DGUNetPlus) subclass it, so the weights keep the authors' names."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.common import CAB, ResBlock, conv, default_conv
from .blocks.unet import Encoder


class DGUNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (n_feat ch), 1/2, 1/4, 1/8 (bottleneck)]: the stage-1 U-Net features
    for the input replicate-padded to a multiple of 8, as the network pads it."""
    mult = 8

    def __init__(self, n_feat=80, scale_unetfeats=48, kernel_size=3, reduction=4, bias=False, **_):
        super().__init__()
        # The authors share one PReLU between all CABs of a network (act) and one between all ResBlocks (the default
        # argument of ResBlock); both are kept shared here, per network.
        self._act = [nn.PReLU()]             # a list: not a registered module (keys come only from the users)
        self._res_act = [nn.PReLU()]
        self.phi_0 = self._resblock()
        self.phit_0 = self._resblock()
        self.r0 = nn.Parameter(torch.full((1,), 0.5))
        self.shallow_feat1 = self._shallow(n_feat, kernel_size, reduction, bias)
        self.stage1_encoder = Encoder(n_feat, scale_unetfeats, csff=False, depth=4)
        self.feature_info = [{"num_chs": n_feat + scale_unetfeats * i, "reduction": 2 ** i,
                              "module": f"stage1_encoder.body.{i}"} for i in range(4)]

    def _resblock(self):
        return ResBlock(default_conv, 3, 3, self._res_act[0])

    def _shallow(self, n_feat, kernel_size, reduction, bias, act=None):
        act = self._act[0] if act is None else act
        return nn.Sequential(conv(3, n_feat, kernel_size, bias=bias), CAB(n_feat, kernel_size, reduction, bias, act))

    def stage1(self, img):
        x1_img = img - self.r0 * self.phit_0(self.phi_0(img) - img)
        feat1, feat_fin1 = self.stage1_encoder(self.shallow_feat1(x1_img))
        return x1_img, feat1, feat_fin1

    @staticmethod
    def pad(x, mult=8):
        h, w = x.shape[-2:]
        ph, pw = -h % mult, -w % mult
        return F.pad(x, (0, pw, 0, ph), mode="replicate") if (ph or pw) else x

    def forward(self, x):
        _, feat1, feat_fin1 = self.stage1(self.pad(x, self.mult))
        return feat1 + [feat_fin1]
