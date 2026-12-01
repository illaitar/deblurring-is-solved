"""The Mixerblock of LaKDNet: LayerNorm -> large-kernel depthwise/pointwise mixer, LayerNorm -> gated feed-forward."""
import torch.nn as nn
import torch.nn.functional as F

from .norm import LayerNorm


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, 1, 1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Mixerlayer(nn.Module):
    def __init__(self, dim, mix_kernel_size, bias):
        super().__init__()
        k = mix_kernel_size
        self.dense_depth_1 = nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim, bias=bias)
        self.dense_point_1 = nn.Conv2d(dim, dim, 1)
        self.dense_depth_2 = nn.Conv2d(dim, dim, k, 1, k // 2, groups=dim, bias=bias)
        self.dense_point_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        s1 = F.gelu(self.dense_depth_1(x)) + x
        s1 = x + F.gelu(self.dense_point_1(s1))
        s2 = F.gelu(self.dense_depth_2(s1)) + x
        return x + F.gelu(self.dense_point_2(s2))


class Mixerblock(nn.Module):
    def __init__(self, dim, mix_kernel_size, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.mixer = Mixerlayer(dim, mix_kernel_size, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x_src = x
        x = x + self.mixer(self.norm1(x))
        return x_src + self.ffn(self.norm2(x))   # as the authors: the FFN residual starts from the block input
