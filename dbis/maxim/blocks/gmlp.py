"""The multi-axis gated MLP block (MAB): grid gMLP (global mixing) and block gMLP (local mixing)."""
import torch
import torch.nn as nn

from .ops import Dense, LayerNorm, block_images, gelu, unblock_images


class MlpBlock(nn.Module):
    def __init__(self, c, mlp_dim, bias=True):
        super().__init__()
        self.Dense_0 = Dense(c, mlp_dim, bias)
        self.Dense_1 = Dense(mlp_dim, c, bias)

    def forward(self, x):
        return self.Dense_1(gelu(self.Dense_0(x)))


class GridGatingUnit(nn.Module):
    """Spatial gating over the grid axis (dim -3)."""

    def __init__(self, c, n, bias=True):
        super().__init__()
        self.intermediate_layernorm = LayerNorm(c // 2)
        self.Dense_0 = Dense(n, n, bias)

    def forward(self, x):
        u, v = x.chunk(2, dim=-1)
        v = self.intermediate_layernorm(v)
        v = self.Dense_0(v.transpose(-1, -3)).transpose(-1, -3)
        return u * (v + 1.0)


class BlockGatingUnit(nn.Module):
    """Spatial gating over the within-block axis (dim -2)."""

    def __init__(self, c, n, bias=True):
        super().__init__()
        self.intermediate_layernorm = LayerNorm(c // 2)
        self.Dense_0 = Dense(n, n, bias)

    def forward(self, x):
        u, v = x.chunk(2, dim=-1)
        v = self.intermediate_layernorm(v)
        v = self.Dense_0(v.transpose(-1, -2)).transpose(-1, -2)
        return u * (v + 1.0)


class GridGmlpLayer(nn.Module):
    def __init__(self, c, grid_size, factor=2, bias=True):
        super().__init__()
        self.grid_size = tuple(grid_size)
        self.LayerNorm = LayerNorm(c)
        self.in_project = Dense(c, c * factor, bias)
        self.GridGatingUnit = GridGatingUnit(c * factor, grid_size[0] * grid_size[1], bias)
        self.out_project = Dense(c * factor // 2, c, bias)

    def forward(self, x):
        n, h, w, c = x.shape
        gh, gw = self.grid_size
        fh, fw = h // gh, w // gw
        x = block_images(x, fh, fw)
        y = self.out_project(self.GridGatingUnit(gelu(self.in_project(self.LayerNorm(x)))))
        return unblock_images(x + y, gh, gw, fh, fw)


class BlockGmlpLayer(nn.Module):
    def __init__(self, c, block_size, factor=2, bias=True):
        super().__init__()
        self.block_size = tuple(block_size)
        self.LayerNorm = LayerNorm(c)
        self.in_project = Dense(c, c * factor, bias)
        self.BlockGatingUnit = BlockGatingUnit(c * factor, block_size[0] * block_size[1], bias)
        self.out_project = Dense(c * factor // 2, c, bias)

    def forward(self, x):
        n, h, w, c = x.shape
        fh, fw = self.block_size
        gh, gw = h // fh, w // fw
        x = block_images(x, fh, fw)
        y = self.out_project(self.BlockGatingUnit(gelu(self.in_project(self.LayerNorm(x)))))
        return unblock_images(x + y, gh, gw, fh, fw)


class ResidualSplitHeadMultiAxisGmlpLayer(nn.Module):
    """MAB: half of the channels through the grid gMLP, half through the block gMLP."""

    def __init__(self, c, block_size, grid_size, block_gmlp_factor=2, grid_gmlp_factor=2, input_proj_factor=2,
                 bias=True):
        super().__init__()
        self.LayerNorm_in = LayerNorm(c)
        self.in_project = Dense(c, c * input_proj_factor, bias)
        h = c * input_proj_factor // 2
        self.GridGmlpLayer = GridGmlpLayer(h, grid_size, grid_gmlp_factor, bias)
        self.BlockGmlpLayer = BlockGmlpLayer(h, block_size, block_gmlp_factor, bias)
        self.out_project = Dense(c * input_proj_factor, c, bias)

    def forward(self, x):
        shortcut = x
        x = gelu(self.in_project(self.LayerNorm_in(x)))
        u, v = x.chunk(2, dim=-1)
        x = torch.cat([self.GridGmlpLayer(u), self.BlockGmlpLayer(v)], dim=-1)
        return self.out_project(x) + shortcut
