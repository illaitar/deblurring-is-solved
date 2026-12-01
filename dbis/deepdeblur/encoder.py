"""The encoder of DeepDeblur: the coarse-to-fine pass of the scale ResNets up to the trunk features of each scale.
The full network (net.py) subclasses it, so the weights keep the authors' names (body_models, conv_end_models)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.pyramid import gauss_reduce
from .blocks.resnet import ConvEnd, ResNet


class DeepDeblurEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> trunk features [1/1, 1/2, 1/4] (n_feats channels each) of the input
    replicate-padded to a multiple of 2**(n_scales-1)."""

    def __init__(self, n_resblocks=19, n_feats=64, kernel_size=5, n_scales=3, rgb_range=255, **_):
        super().__init__()
        self.rgb_range, self.mean, self.n_scales = rgb_range, rgb_range / 2, n_scales
        self.mult = 2 ** (n_scales - 1)
        self.body_models = nn.ModuleList([ResNet(6 if s < n_scales - 1 else 3, 3, n_feats, kernel_size, n_resblocks)
                                          for s in range(n_scales)])            # 0: fine ... n_scales-1: coarse
        self.conv_end_models = nn.ModuleList([nn.Identity()] + [ConvEnd(3, 12, kernel_size) for _ in range(1, n_scales)])
        self.feature_info = [{"num_chs": n_feats, "reduction": 2 ** s, "module": f"body_models.{s}"}
                             for s in range(n_scales)]

    def _pyramid(self, x):
        """x padded, [0, 1] -> [fine, ..., coarse] on 0..rgb_range minus the mean, as the authors' demo."""
        p = [x * self.rgb_range]
        for _ in range(1, self.n_scales):
            p.append(gauss_reduce(p[-1]))
        return [v - self.mean for v in p]

    def _pad_input(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")

    def run(self, x, feats=False):
        pyr = self._pyramid(x)
        f, out = [None] * self.n_scales, [None] * self.n_scales
        inp = pyr[-1]
        for s in range(self.n_scales - 1, -1, -1):
            f[s] = self.body_models[s].features(inp)
            out[s] = self.body_models[s].body[-1](f[s])
            if s > 0:
                inp = torch.cat((pyr[s - 1], self.conv_end_models[s](out[s])), 1)
        return f if feats else out

    def forward(self, x):
        return self.run(self._pad_input(x), feats=True)
