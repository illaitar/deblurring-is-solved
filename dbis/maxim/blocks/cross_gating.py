"""The cross-gating block (CGB): two signals modulate each other with multi-axis spatial gating weights."""
import torch
import torch.nn as nn

from .ops import Conv, ConvTranspose, Dense, LayerNorm, block_images, gelu, unblock_images


class GetSpatialGatingWeights(nn.Module):
    def __init__(self, c, block_size, grid_size, input_proj_factor=2, bias=True):
        super().__init__()
        self.block_size, self.grid_size = tuple(block_size), tuple(grid_size)
        self.LayerNorm_in = LayerNorm(c)
        self.in_project = Dense(c, c * input_proj_factor, bias)
        self.Dense_0 = Dense(grid_size[0] * grid_size[1], grid_size[0] * grid_size[1], bias)
        self.Dense_1 = Dense(block_size[0] * block_size[1], block_size[0] * block_size[1], bias)
        self.out_project = Dense(c * input_proj_factor, c, bias)

    def forward(self, x):
        n, h, w, c = x.shape
        x = gelu(self.in_project(self.LayerNorm_in(x)))
        u, v = x.chunk(2, dim=-1)
        gh, gw = self.grid_size
        fh, fw = h // gh, w // gw
        u = block_images(u, fh, fw)
        u = self.Dense_0(u.transpose(-1, -3)).transpose(-1, -3)
        u = unblock_images(u, gh, gw, fh, fw)
        fh, fw = self.block_size
        gh, gw = h // fh, w // fw
        v = block_images(v, fh, fw)
        v = self.Dense_1(v.transpose(-1, -2)).transpose(-1, -2)
        v = unblock_images(v, gh, gw, fh, fw)
        return self.out_project(torch.cat([u, v], dim=-1))


class CrossGatingBlock(nn.Module):
    """x (cin_x ch), y (cin_y ch; upsampled 2x first if upsample_y) -> (x, y) with `features` channels."""

    def __init__(self, features, cin_x, cin_y, block_size, grid_size, input_proj_factor=2, upsample_y=True, bias=True):
        super().__init__()
        self.upsample_y = upsample_y
        if upsample_y:
            self.ConvTranspose_0 = ConvTranspose(cin_y, features, bias)
            cin_y = features
        c = features
        self.Conv_0 = Conv(cin_x, c, 1, bias=bias)
        self.Conv_1 = Conv(cin_y, c, 1, bias=bias)
        self.LayerNorm_x = LayerNorm(c)
        self.in_project_x = Dense(c, c, bias)
        self.SplitHeadMultiAxisGating_x = GetSpatialGatingWeights(c, block_size, grid_size, input_proj_factor, bias)
        self.LayerNorm_y = LayerNorm(c)
        self.in_project_y = Dense(c, c, bias)
        self.SplitHeadMultiAxisGating_y = GetSpatialGatingWeights(c, block_size, grid_size, input_proj_factor, bias)
        self.out_project_y = Dense(c, c, bias)
        self.out_project_x = Dense(c, c, bias)

    def forward(self, x, y):
        if self.upsample_y:
            y = self.ConvTranspose_0(y)
        x = self.Conv_0(x)
        y = self.Conv_1(y)
        sx, sy = x, y
        x = gelu(self.in_project_x(self.LayerNorm_x(x)))
        gx = self.SplitHeadMultiAxisGating_x(x)
        y = gelu(self.in_project_y(self.LayerNorm_y(y)))
        gy = self.SplitHeadMultiAxisGating_y(y)
        y = self.out_project_y(y * gx) + sy
        x = self.out_project_x(x * gy) + y + sx
        return x, y
