"""The per-frame extractor and the recurrent propagation of CDVD-TSPNL (basicsr/archs/deblur_arch.py extractor_2DRes,
manual_conv3d_propagation_forward / _backward, arch_util ResidualBlockNoBN / ResidualBlockNoBN2D), weight names kept."""
import torch
import torch.nn as nn

from .spynet import flow_warp


class ResidualBlockNoBN(nn.Module):
    def __init__(self, num_feat=64, res_scale=1):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale


class ResidualBlockNoBN2D(nn.Module):
    """The same block as a (1, 3, 3) Conv3d over (b, c, t, h, w)."""

    def __init__(self, num_feat=64, res_scale=1):
        super().__init__()
        self.res_scale = res_scale
        self.conv1 = nn.Conv3d(num_feat, num_feat, (1, 3, 3), 1, (0, 1, 1), bias=True)
        self.conv2 = nn.Conv3d(num_feat, num_feat, (1, 3, 3), 1, (0, 1, 1), bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x))) * self.res_scale


class ResidualBlocks2D(nn.Module):
    def __init__(self, num_feat=64, num_block=30):
        super().__init__()
        self.main = nn.Sequential(nn.Sequential(*[ResidualBlockNoBN(num_feat) for _ in range(num_block)]))  # make_layer

    def forward(self, x):
        return self.main(x)


class Extractor2DRes(nn.Module):
    """(b, t, 3, h, w) -> (b, c, t, h, w)."""

    def __init__(self, inchan=3, num_feat=64, num_block=3):
        super().__init__()
        self.conv = nn.Conv3d(inchan, num_feat, (1, 3, 3), 1, (0, 1, 1), bias=True)
        self.main = nn.Sequential(nn.Sequential(*[ResidualBlockNoBN2D(num_feat) for _ in range(num_block)]))  # make_layer

    def forward(self, feat):
        return self.main(self.conv(feat.permute(0, 2, 1, 3, 4)))


class Propagation(nn.Module):
    """manual_conv3d_propagation_backward (backward=True) / _forward: (b, t, c, h, w), flows (b, t-1, 2, h, w) ->
    (b, c, t, h, w). The residual stack keeps the authors' (misspelt) name resblock_bcakward2d in both directions."""

    def __init__(self, num_feat=64, num_block=15, backward=False):
        super().__init__()
        self.backward = backward
        self.conv_downchan = nn.Conv2d(num_feat * 2, num_feat, 1, 1, 0, bias=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.resblock_bcakward2d = ResidualBlocks2D(num_feat, num_block)

    def forward(self, feature, flows):
        b, t, c, h, w = feature.size()
        outs = []
        feat_prop = feature.new_zeros(b, c, h, w)
        order = range(t - 1, -1, -1) if self.backward else range(0, t)
        for i in order:
            x_feat = feature[:, i, :, :, :]
            if self.backward and i < t - 1:
                feat_prop = flow_warp(feat_prop, flows[:, i, :, :, :].permute(0, 2, 3, 1))
            elif not self.backward and i > 0:
                feat_prop = flow_warp(feat_prop, flows[:, i - 1, :, :, :].permute(0, 2, 3, 1))
            feat_prop = self.lrelu(self.conv_downchan(torch.cat([x_feat, feat_prop], dim=1)))
            feat_prop = self.resblock_bcakward2d(feat_prop)
            outs.append(feat_prop)
        if self.backward:
            outs = outs[::-1]
        return torch.stack(outs, dim=2)
