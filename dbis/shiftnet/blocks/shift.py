"""The grouped spatial-temporal shift block of Shift-Net+ (the authors' Encoder_shift_block): eight pairs of gated
blocks, each pair fed with the features plus a group of channels shifted one frame in time (forward and backward in
turn) and then shifted in space in 24 directions by 4 or 8 px."""
import torch
import torch.nn as nn

from .layers import CAB1, CAB2


def spatial_shift(hw, number, s=4):
    """The authors' spatial_shift2: channel groups moved by (dy, dx) in {0, +-s, +-2s}, zeros where nothing arrives."""
    n2 = (number - 1) // 2
    n1 = number - 2 * n2
    o = torch.zeros_like(hw)
    o[:, 0 * n2:1 * n2, s * 2:, s * 2:] = hw[:, 0 * n2:1 * n2, :-s * 2, :-s * 2]
    o[:, 1 * n2:2 * n2, s * 2:, s:] = hw[:, 1 * n2:2 * n2, :-s * 2, :-s]
    o[:, 2 * n2:3 * n2, s * 2:, 0:] = hw[:, 2 * n2:3 * n2, :-s * 2, :]
    o[:, 3 * n2:4 * n2, s * 2:, 0:-s] = hw[:, 3 * n2:4 * n2, :-s * 2, s:]
    o[:, 4 * n2:5 * n2, s * 2:, 0:-s * 2] = hw[:, 4 * n2:5 * n2, :-s * 2, s * 2:]
    o[:, 5 * n2:6 * n2, 0:-s * 2, s * 2:] = hw[:, 5 * n2:6 * n2, s * 2:, :-s * 2]
    o[:, 6 * n2:7 * n2, 0:-s * 2, s:] = hw[:, 6 * n2:7 * n2, s * 2:, :-s]
    o[:, 7 * n2:8 * n2, 0:-s * 2, 0:] = hw[:, 7 * n2:8 * n2, s * 2:, :]
    o[:, 8 * n2:9 * n2, 0:-s * 2, 0:-s] = hw[:, 8 * n2:9 * n2, s * 2:, s:]
    o[:, 9 * n2:10 * n2, 0:-s * 2, 0:-s * 2] = hw[:, 9 * n2:10 * n2, s * 2:, s * 2:]
    o[:, 10 * n2:11 * n2, s:, s * 2:] = hw[:, 10 * n2:11 * n2, :-s, :-s * 2]
    o[:, 11 * n2:12 * n2, s:, 0:-s * 2] = hw[:, 11 * n2:12 * n2, :-s, s * 2:]
    o[:, 12 * n2:13 * n2, :, s * 2:] = hw[:, 12 * n2:13 * n2, :, :-s * 2]
    o[:, 13 * n2:14 * n2, :, 0:-s * 2] = hw[:, 13 * n2:14 * n2, :, s * 2:]
    o[:, 14 * n2:15 * n2, 0:-s, s * 2:] = hw[:, 14 * n2:15 * n2, s:, :-s * 2]
    o[:, 15 * n2:16 * n2, 0:-s, 0:-s * 2] = hw[:, 15 * n2:16 * n2, s:, s * 2:]
    b = 16 * n2
    o[:, b + 0 * n1:b + 1 * n1, s:, s:] = hw[:, b + 0 * n1:b + 1 * n1, :-s, :-s]
    o[:, b + 1 * n1:b + 2 * n1, s:, 0:] = hw[:, b + 1 * n1:b + 2 * n1, :-s, :]
    o[:, b + 2 * n1:b + 3 * n1, s:, 0:-s] = hw[:, b + 2 * n1:b + 3 * n1, :-s, s:]
    o[:, b + 3 * n1:b + 4 * n1, :, s:] = hw[:, b + 3 * n1:b + 4 * n1, :, :-s]
    o[:, b + 4 * n1:b + 5 * n1, :, 0:-s] = hw[:, b + 4 * n1:b + 5 * n1, :, s:]
    o[:, b + 5 * n1:b + 6 * n1, 0:-s, s:] = hw[:, b + 5 * n1:b + 6 * n1, s:, :-s]
    o[:, b + 6 * n1:b + 7 * n1, 0:-s, 0:] = hw[:, b + 6 * n1:b + 7 * n1, s:, :]
    o[:, b + 7 * n1:b + 8 * n1, 0:-s, 0:-s] = hw[:, b + 7 * n1:b + 8 * n1, s:, s:]
    return o


class Encoder_shift_block(nn.Module):  # noqa: N801 (the authors' name)
    def __init__(self, n_features, kernel_size=3, reduction=4, bias=False):
        super().__init__()
        n_feat = n_features
        self.number = number = n_feat // 2 // 8
        for name in ["encoder_level1"] + [f"encoder_level1_{i}" for i in range(1, 8)]:
            setattr(self, name, nn.Sequential(CAB2(n_feat, 5, reduction, bias=bias, add_channel=8 * number),
                                              CAB1(n_feat, 5, reduction, bias=bias)))

    def channel_shift(self, x, div=2, reverse=False):
        """Frames are the batch: half of the channels rolled one frame forward (or back), the first (last) frame kept;
        8 * number of the resulting channels shifted in space and appended."""
        B, C, H, W = x.shape
        slice_c = C // div
        if reverse:
            slice_c = -slice_c
        y1 = torch.roll(x.view(1, B * C, H, W), slice_c, 1).view(B, C, H, W)
        if not reverse:
            y = torch.cat((x[0:1], y1[1:]), dim=0)
            hw = y[:, 0:8 * self.number]
        else:
            y = torch.cat((y1[0:-1], x[-1:]), dim=0)
            hw = y[:, -8 * self.number:]
        return torch.cat((y, spatial_shift(hw, self.number)), dim=1)

    def forward(self, x, reverse=0):
        x = self.encoder_level1(self.channel_shift(x))
        for i in range(1, 8):                    # the time shift alternates: back, forward, back, ...
            x = getattr(self, f"encoder_level1_{i}")(self.channel_shift(x, reverse=(i % 2 == 1)))
        return x
