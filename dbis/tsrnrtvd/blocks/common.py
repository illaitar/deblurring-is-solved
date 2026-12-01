"""Common parts of TSRNN_BT1 (the authors' models/new_blocks.py): LeakyReLU(0.1), the residual block RB, pad_dp."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def lrelu():
    return nn.LeakyReLU(0.1, inplace=True)


class RB(nn.Module):
    """Conv3x3 -> LReLU -> Conv3x3 + x."""

    def __init__(self, C):
        super().__init__()
        self.conv1 = nn.Conv2d(C, C, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(C, C, 3, 1, 1, bias=True)
        self.act = lrelu()

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


def make_rb_stack(C, n):
    return nn.Sequential(*[RB(C) for _ in range(n)])


def pad_dp(dp: torch.Tensor, P: int = 4) -> torch.Tensor:
    """(B, 2) displacement -> (B, P), zero-padded."""
    if dp.shape[-1] >= P:
        return dp[..., :P]
    return F.pad(dp, (0, P - dp.shape[-1]), value=0.0)
