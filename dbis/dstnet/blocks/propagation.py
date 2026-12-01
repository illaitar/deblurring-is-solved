"""The recurrent propagation of DSTNet (manual_conv3d_propagation_backward / _forward of basicsr/archs/deblur_arch.py):
the current frame's features and the propagated ones are fused by a conv and two sigmoid gates, filtered by the
pixel-wise dynamic conv and refined by residual blocks."""
import torch
import torch.nn as nn

from ...dstnetplus.blocks.propagation import ResidualBlocks2D
from .dynconv import IDynamicDWConv


class Propagation(nn.Module):
    """One direction (backward: from the last frame to the first, the outputs returned in frame order).
    forward(feature (b, t, c, h, w)) -> (b, t, c, h, w). step(x, feat_prop) is one recurrence step (the unit that
    DSTNet._compile compiles). channels_last: every step's features in channels_last (set with the weights' layout by
    DSTNet.prop_channels_last)."""
    channels_last = False

    def __init__(self, c, num_block, backward):
        super().__init__()
        self.num_feat, self.backward = c, backward
        self.conv1 = nn.Conv2d(c * 2, c * 2, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=True)
        self.conv3 = nn.Conv2d(c, c, 3, 1, 1, bias=True)
        self.kernel_conv_pixel = IDynamicDWConv(c, 3, 1, 4, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.resblock_bcakward2d = ResidualBlocks2D(c, num_block)          # (the authors' name)

    def step(self, x, feat_prop):
        f = self.lrelu(self.conv1(torch.cat([x, feat_prop], dim=1)))
        p1, p2 = torch.split(f, self.num_feat, dim=1)
        feat_prop = p1 * torch.sigmoid(self.conv2(p1)) + p2 * torch.sigmoid(self.conv3(p2))
        return self.resblock_bcakward2d(self.kernel_conv_pixel(feat_prop))

    def forward(self, feature, upto=None):
        """upto: only the outputs of frames 0 .. upto-1 are kept (b, upto, c, h, w); all steps still run."""
        b, t, c, h, w = feature.size()
        outs = []
        feat_prop = feature.new_zeros(b, c, h, w)
        mf = torch.channels_last if self.channels_last else None
        if mf:
            feat_prop = feat_prop.contiguous(memory_format=mf)
        for i in (range(t - 1, -1, -1) if self.backward else range(t)):
            x = feature[:, i] if mf is None else feature[:, i].contiguous(memory_format=mf)
            feat_prop = self.step(x, feat_prop)
            if upto is None or i < upto:
                outs.append(feat_prop)
        return torch.stack(outs[::-1] if self.backward else outs, dim=1)
