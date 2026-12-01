"""The U-Net parts of a MAXIM stage: encoder block, decoder block, bottleneck block, SAM, UpSampleRatio."""
import torch
import torch.nn as nn

from .channel_attention import RCAB, RDCAB
from .cross_gating import CrossGatingBlock
from .gmlp import ResidualSplitHeadMultiAxisGmlpLayer
from .ops import Conv, ConvTranspose, resize_bilinear


class UNetEncoderBlock(nn.Module):
    def __init__(self, cin, features, block_size, grid_size, num_groups=2, lrelu_slope=0.2, block_gmlp_factor=2,
                 grid_gmlp_factor=2, input_proj_factor=2, channels_reduction=4, downsample=True, use_global_mlp=True,
                 bias=True, use_cross_gating=False):
        super().__init__()
        self.num_groups, self.downsample, self.use_global_mlp = num_groups, downsample, use_global_mlp
        self.Conv_0 = Conv(cin, features, 1, bias=bias)
        for i in range(num_groups):
            if use_global_mlp:
                self.add_module(f"SplitHeadMultiAxisGmlpLayer_{i}", ResidualSplitHeadMultiAxisGmlpLayer(
                    features, block_size, grid_size, block_gmlp_factor, grid_gmlp_factor, input_proj_factor, bias))
            self.add_module(f"channel_attention_block_1{i}", RCAB(features, channels_reduction, lrelu_slope, bias))
        if use_cross_gating:
            self.cross_gating_block = CrossGatingBlock(features, features, features, block_size, grid_size,
                                                       input_proj_factor, upsample_y=False, bias=bias)
        if downsample:
            self.Conv_1 = Conv(features, features, 4, stride=2, bias=bias)

    def forward(self, x, skip=None, enc=None, dec=None):
        if skip is not None:
            x = torch.cat([x, skip], dim=-1)
        x = self.Conv_0(x)
        shortcut = x
        for i in range(self.num_groups):
            if self.use_global_mlp:
                x = getattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}")(x)
            x = getattr(self, f"channel_attention_block_1{i}")(x)
        x = x + shortcut
        if enc is not None and dec is not None:
            x, _ = self.cross_gating_block(x, enc + dec)
        if self.downsample:
            return self.Conv_1(x), x
        return x


class UNetDecoderBlock(nn.Module):
    def __init__(self, cin, cin_bridge, features, block_size, grid_size, num_groups=2, lrelu_slope=0.2,
                 block_gmlp_factor=2, grid_gmlp_factor=2, channels_reduction=4, use_global_mlp=True, bias=True):
        super().__init__()
        self.ConvTranspose_0 = ConvTranspose(cin, features, bias)
        self.UNetEncoderBlock_0 = UNetEncoderBlock(
            features + cin_bridge, features, block_size, grid_size, num_groups, lrelu_slope, block_gmlp_factor,
            grid_gmlp_factor, 2, channels_reduction, downsample=False, use_global_mlp=use_global_mlp, bias=bias)

    def forward(self, x, bridge=None):
        return self.UNetEncoderBlock_0(self.ConvTranspose_0(x), skip=bridge)


class BottleneckBlock(nn.Module):
    def __init__(self, features, block_size, grid_size, num_groups=2, block_gmlp_factor=2, grid_gmlp_factor=2,
                 input_proj_factor=2, channels_reduction=4, bias=True):
        super().__init__()
        self.num_groups = num_groups
        self.input_proj = Conv(features, features, 1, bias=bias)
        for i in range(num_groups):
            self.add_module(f"SplitHeadMultiAxisGmlpLayer_{i}", ResidualSplitHeadMultiAxisGmlpLayer(
                features, block_size, grid_size, block_gmlp_factor, grid_gmlp_factor, input_proj_factor, bias))
            self.add_module(f"channel_attention_block_1_{i}", RDCAB(features, channels_reduction, bias))

    def forward(self, x):
        x = self.input_proj(x)
        shortcut = x
        for i in range(self.num_groups):
            x = getattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}")(x)
            x = getattr(self, f"channel_attention_block_1_{i}")(x)
        return x + shortcut


class UpSampleRatio(nn.Module):
    """jax.image.resize bilinear by `ratio` (int(h * ratio)), then a 1x1 conv."""

    def __init__(self, cin, features, ratio, bias=True):
        super().__init__()
        self.ratio = ratio
        self.Conv_0 = Conv(cin, features, 1, bias=bias)

    def forward(self, x):
        n, h, w, c = x.shape
        return self.Conv_0(resize_bilinear(x, int(h * self.ratio), int(w * self.ratio)))


class SAM(nn.Module):
    """Supervised attention module (MPRNet) between stages."""

    def __init__(self, features, output_channels=3, bias=True):
        super().__init__()
        self.Conv_0 = Conv(features, features, 3, bias=bias)
        self.Conv_1 = Conv(features, output_channels, 3, bias=bias)
        self.Conv_2 = Conv(output_channels, features, 3, bias=bias)

    def forward(self, x, x_image):
        x1 = self.Conv_0(x)
        image = self.Conv_1(x) + x_image
        x1 = x1 * self.Conv_2(image).sigmoid()
        return x1 + x, image
