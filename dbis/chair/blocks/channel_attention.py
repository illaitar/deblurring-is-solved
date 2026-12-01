"""depth_channel_att of ChaIR (models/layers.py): a 1x3 filter along the channel axis, predicted per channel from the
global average (1x1 conv, BatchNorm, tanh), applied with reflect padding; out = filtered * gamma + x * beta."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class depth_channel_att(nn.Module):  # noqa: N801  (the authors' name)
    def __init__(self, dim, kernel=3):
        super().__init__()
        self.kernel = (1, kernel)
        self.pad = nn.ReflectionPad2d((kernel // 2, kernel // 2, 0, 0))
        self.conv = nn.Conv2d(dim, kernel * dim, kernel_size=1, stride=1, bias=False, groups=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.filter_act = nn.Tanh()
        self.filter_bn = nn.BatchNorm2d(kernel * dim)
        self.gamma = nn.Parameter(torch.zeros(dim, 1, 1))
        self.beta = nn.Parameter(torch.ones(dim, 1, 1))

    def forward(self, x):
        filt = self.filter_act(self.filter_bn(self.conv(self.gap(x))))
        b, c, h, w = filt.shape
        filt = filt.view(b, self.kernel[1], c // self.kernel[1], h * w).permute(0, 1, 3, 2).contiguous()
        B, C, H, W = x.shape
        out = x.permute(0, 2, 3, 1).view(B, H * W, C).unsqueeze(1)
        out = F.unfold(self.pad(out), kernel_size=self.kernel, stride=1)
        out = out.view(B, self.kernel[1], H * W, -1)
        out = torch.sum(out * filt, dim=1, keepdim=True).permute(0, 3, 1, 2).reshape(B, C, H, W)
        return out * self.gamma + x * self.beta
