"""DCNv2Pack of BasicSR (basicsr/archs/arch_util.py): a modulated deformable 3x3 conv whose offsets and masks come
from a second feature map (conv_offset). As in the benchmark run, the conv itself is torchvision.ops.deform_conv2d
(BasicSR's branch for torchvision >= 0.9). The authors' warning on a large mean offset is left out (a log line only)."""
import torch
import torch.nn as nn
from torchvision.ops import deform_conv2d


class DCNv2Pack(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, deformable_groups=8):
        super().__init__()
        k = kernel_size
        self.stride, self.padding, self.dilation = stride, padding, dilation
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, k, k))
        self.bias = nn.Parameter(torch.empty(out_channels))
        self.conv_offset = nn.Conv2d(in_channels, deformable_groups * 3 * k * k, k, stride, padding, dilation, bias=True)

    def forward(self, x, feat):
        o1, o2, mask = torch.chunk(self.conv_offset(feat), 3, dim=1)
        offset = torch.cat((o1, o2), dim=1)
        return deform_conv2d(x, offset, self.weight, self.bias, (self.stride, self.stride),
                             (self.padding, self.padding), (self.dilation, self.dilation), torch.sigmoid(mask))
