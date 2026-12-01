"""The two transformer blocks of ShuffleFormer and the layer that alternates them (the authors' BasicLocalBlock,
BasicShuffleBlock, BasicShuffleLayer, as the released model uses them: no shift, no modulators, no mask, no dropout).

BasicShuffleBlock permutes the rows and the columns of the token map at random, attends inside 8x8 windows of the
permuted map (so a window gathers tokens from all over the frame) and permutes back. At eval it does this `repeat`
times on copies of the input and averages (the authors' repeat_num, 16 in their README test). The permutations are
drawn from a Python random.Random (`rng`, shared by all blocks of a network and reseeded per frame by net.py), with the
same calls in the same order as the authors' random.shuffle, so a seed gives their outputs exactly."""
import random

import torch
import torch.nn as nn

from .attention import WindowAttention, window_partition, window_reverse
from .leff import LeFF


class BasicLocalBlock(nn.Module):
    """LayerNorm, attention in non-overlapping win x win windows, residual; LayerNorm, LeFF, residual."""

    def __init__(self, dim, input_resolution, num_heads, win_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None):
        super().__init__()
        self.win_size = min(win_size, min(input_resolution))   # the authors' rule (8 at every level of the model)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (self.win_size, self.win_size), num_heads, qkv_bias, qk_scale)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = LeFF(dim, int(dim * mlp_ratio))

    def forward(self, x, hw):
        B, L, C = x.shape
        H, W = hw
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        win = window_partition(x, self.win_size).view(-1, self.win_size * self.win_size, C)
        win = self.attn(win).view(-1, self.win_size, self.win_size, C)
        x = shortcut + window_reverse(win, self.win_size, H, W).view(B, H * W, C)
        return x + self.mlp(self.norm2(x), hw)


class BasicShuffleBlock(nn.Module):
    """Depthwise 5x5 conv (PEG) added, LayerNorm, random row/column shuffle, window attention, shuffle back, residual;
    LayerNorm, LeFF, residual. At eval: `repeat` shuffles of copies of the input, averaged."""

    def __init__(self, dim, input_resolution, num_heads, win_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 kernelsize=5, repeat=4):
        super().__init__()
        self.win_size = win_size
        self.PEG = nn.Conv2d(dim, dim, kernel_size=kernelsize, stride=1, padding=kernelsize // 2, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, (win_size, win_size), num_heads, qkv_bias, qk_scale)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = LeFF(dim, int(dim * mlp_ratio))
        self.repeat = repeat
        self.rng = random.Random(0)                   # replaced by the network's shared generator

    def forward(self, x, hw):
        shortcut = x
        if not self.training:
            x = x.repeat(self.repeat, 1, 1)
        B, L, C = x.shape
        H, W = hw
        x = x.view(B, H, W, C)
        x = (x + self.PEG(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)).view(B, L, C)
        x = self.norm1(x).view(B, H, W, C)
        perms = []
        for _ in range(B):                            # the authors' draws: rows then columns, copy by copy
            ph, pw = list(range(H)), list(range(W))
            self.rng.shuffle(ph)
            self.rng.shuffle(pw)
            perms.append((torch.tensor(ph, device=x.device), torch.tensor(pw, device=x.device)))
        s = torch.stack([x[b][ph][:, pw] for b, (ph, pw) in enumerate(perms)])
        win = window_partition(s, self.win_size).view(-1, self.win_size * self.win_size, C)
        win = self.attn(win).view(-1, self.win_size, self.win_size, C)
        s = window_reverse(win, self.win_size, H, W)
        s = torch.stack([s[b][torch.argsort(ph)][:, torch.argsort(pw)] for b, (ph, pw) in enumerate(perms)])
        s = s.reshape(B, H * W, C)
        if not self.training:
            s = torch.mean(torch.stack(s.chunk(self.repeat, dim=0), dim=0), dim=0)
        x = shortcut + s
        return x + self.mlp(self.norm2(x), hw)


class BasicShuffleLayer(nn.Module):
    """depth blocks: local, shuffle, local, shuffle, ..."""

    def __init__(self, dim, input_resolution, depth, num_heads, win_size, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 repeat=8):
        super().__init__()
        self.blocks = nn.ModuleList(
            BasicShuffleBlock(dim, input_resolution, num_heads, win_size, mlp_ratio, qkv_bias, qk_scale, repeat=repeat)
            if i % 2 else BasicLocalBlock(dim, input_resolution, num_heads, win_size, mlp_ratio, qkv_bias, qk_scale)
            for i in range(depth))

    def forward(self, x, hw):
        for blk in self.blocks:
            x = blk(x, hw)
        return x
