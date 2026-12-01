"""The residual Swin Transformer block (RSTB) of SwinIR: `depth` Swin blocks (every second one shifted by half a
window), a 3x3 conv on the image-shaped map, plus the input. Weight names as the authors' (residual_group.blocks.i,
conv)."""
import torch.nn as nn

from .swin import SwinTransformerBlock


class BasicLayer(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size, mlp_ratio):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim, num_heads, window_size, 0 if i % 2 == 0 else window_size // 2, mlp_ratio)
            for i in range(depth)])

    def forward(self, x, x_size):
        for blk in self.blocks:
            x = blk(x, x_size)
        return x


def to_tokens(x):
    """[B, C, H, W] -> [B, H*W, C]."""
    return x.flatten(2).transpose(1, 2)


def to_map(x, x_size):
    """[B, H*W, C] -> [B, C, H, W]."""
    b, _, c = x.shape
    return x.transpose(1, 2).view(b, c, x_size[0], x_size[1])


class RSTB(nn.Module):
    def __init__(self, dim, depth, num_heads, window_size=8, mlp_ratio=2.0):
        super().__init__()
        self.residual_group = BasicLayer(dim, depth, num_heads, window_size, mlp_ratio)
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, x_size):
        return to_tokens(self.conv(to_map(self.residual_group(x, x_size), x_size))) + x
