"""The encoder of MSDI-Net: the degradation encoder (net_prior + prior_upsampling) and the stage-1 down path
(conv_01, down_path_1). The full network (net.py) subclasses it, so the weights keep the authors' names."""
import torch.nn as nn
import torch.nn.functional as F

from .blocks.prior import ConvEncoder, PriorUpsampling
from .blocks.unet import UNetConvBlock


class MSDINetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> stage-1 features at 1/1 (64 ch), 1/2, 1/4, 1/8, 1/16 (1024 ch) of the
    input replicate-padded to a multiple of 16. self.encode() also returns the degradation latents."""

    def __init__(self, in_chn=3, wf=64, depth=5, relu_slope=0.2, hin_position_left=0, hin_position_right=4, **_):
        super().__init__()
        self.depth = depth
        self.net_prior = ConvEncoder()
        self.prior_upsampling = PriorUpsampling(wf)
        self.conv_01 = nn.Conv2d(in_chn, wf, 3, 1, 1)
        self.down_path_1 = nn.ModuleList()
        prev, info = wf, []
        for i in range(depth):
            hin = hin_position_left <= i <= hin_position_right
            self.down_path_1.append(UNetConvBlock(prev, 2 ** i * wf, i + 1 < depth, relu_slope, use_HIN=hin))
            info.append({"num_chs": 2 ** i * wf, "reduction": 2 ** i, "module": f"down_path_1.{i}"})
            prev = 2 ** i * wf
        self.feature_info = info
        self.mult = 16

    def encode(self, x):
        """x already padded. -> (stage-1 skips [1/1 .. 1/8], bottleneck 1/16, latent maps)."""
        latents = self.prior_upsampling(self.net_prior(x))
        x1 = self.conv_01(x)
        encs = []
        for i, down in enumerate(self.down_path_1):
            if i + 1 < self.depth:
                x1, x1_up = down(x1)
                encs.append(x1_up)
            else:
                x1 = down(x1)
        return encs, x1, latents

    def forward(self, x):
        h, w = x.shape[-2:]
        x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % 16 or w % 16) else x
        encs, bott, _ = self.encode(x)
        return encs + [bott]
