"""The dynamic convolutions of DSTNet (CVPR 2023):
  IDynamicDWConv (basicsr/archs/kpn_pixel.py): a per-pixel 3x3 depthwise kernel predicted at 1/8 of the map and
    upsampled bilinearly, applied by the authors with a CuPy kernel; here plain PyTorch in the kernel's order
    (dbis.dstnetplus.blocks.dynconv.dynamic_dwconv, the same kernel as DSTNet+).
  DynamicDWConv (basicsr/archs/kpn_channel.py): one 3x3 depthwise kernel per sample and channel from a global pool,
    applied as a grouped conv (as the authors do)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...dstnetplus.blocks.dynconv import ResBlock, dynamic_dwconv


class IDynamicDWConv(nn.Module):
    """avg pool by `down`, 3 ResBlocks, max pool by 2, 3 ResBlocks, 1x1 conv to k*k weights per group, bilinear
    upsampling by 2*down (scale_factor, as the authors), then the dynamic depthwise conv (no bias)."""
    exact = True

    def __init__(self, channels, kernel_size=3, group_channels=1, down=4, conv_group=1):
        super().__init__()
        self.kernel_size, self.channels, self.down = kernel_size, channels, down
        self.groups = channels // group_channels
        self.Block1 = nn.Sequential(*[ResBlock(channels, kernel_size, conv_group) for _ in range(3)])
        self.Block2 = nn.Sequential(*[ResBlock(channels, kernel_size, conv_group) for _ in range(3)])
        self.tokernel = nn.Conv2d(channels, kernel_size ** 2 * self.groups, 1, 1, 0)

    fast = False      # dbisf: each of the k*k kernel taps upsampled on its own, right where it is applied (fusable)

    def forward(self, x):
        y = self.Block1(F.avg_pool2d(x, self.down, self.down))
        weight = self.tokernel(self.Block2(F.max_pool2d(y, 2, 2)))
        if self.fast and self.groups == self.channels:
            b, _, hl, wl = weight.shape
            k = self.kernel_size
            wl6 = weight.reshape(b, self.groups, k, k, hl, wl)
            h, w = x.shape[-2:]
            p = (k - 1) // 2
            xp = F.pad(x, (p, p, p, p))
            out = None
            for a in range(k):
                for bb in range(k):
                    wk = F.interpolate(wl6[:, :, a, bb], scale_factor=2 * self.down, mode="bilinear")
                    xk = xp[:, :, a:a + h, bb:bb + w]
                    out = wk * xk if out is None else torch.addcmul(out, wk, xk)
            return out
        weight = F.interpolate(weight, scale_factor=2 * self.down, mode="bilinear")
        b, c, h, w = weight.shape
        weight = weight.view(b, self.groups, self.kernel_size, self.kernel_size, h, w)
        return dynamic_dwconv(x, weight, self.exact)


class DynamicDWConv(nn.Module):
    """3 depthwise convs at 1/2, max pool, 3 depthwise convs, global average, 1x1 conv to k*k weights per channel; the
    per-sample kernels applied as one grouped conv with the shared bias."""

    def __init__(self, channels, kernel_size=3, stride=1, groups=1):
        super().__init__()
        self.channels, self.kernel_size, self.stride, self.padding, self.groups = (
            channels, kernel_size, stride, kernel_size // 2, groups)
        self.Block1 = nn.Sequential(*[nn.Conv2d(channels, channels, kernel_size, 1, kernel_size // 2, groups=channels)
                                      for _ in range(3)])
        self.Block2 = nn.Sequential(*[nn.Conv2d(channels, channels, kernel_size, 1, kernel_size // 2, groups=channels)
                                      for _ in range(3)])
        self.tokernel = nn.Conv2d(channels, kernel_size ** 2 * channels, 1, 1, 0)
        self.bias = nn.Parameter(torch.zeros(channels))

    fast = False      # dbisf: the per-sample kernels applied as nine shifted multiply-adds (stride 1), fusable

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.Block2(F.max_pool2d(self.Block1(F.avg_pool2d(x, 2, 2)), 2, 2))
        weight = self.tokernel(F.adaptive_avg_pool2d(y, (1, 1)))
        if self.fast and self.stride == 1 and self.groups == self.channels:
            k, p = self.kernel_size, self.padding
            wk = weight.view(b, c, k, k, 1, 1)
            xp = F.pad(x, (p, p, p, p))
            out = self.bias.view(1, c, 1, 1).to(x.dtype)
            for a in range(k):
                for bb in range(k):
                    out = out + wk[:, :, a, bb] * xp[:, :, a:a + h, bb:bb + w]
            return out
        weight = weight.view(b * self.channels, 1, self.kernel_size, self.kernel_size)
        x = F.conv2d(x.reshape(1, -1, h, w), weight, self.bias.repeat(b), stride=self.stride, padding=self.padding,
                     groups=b * self.groups)
        return x.view(b, c, x.shape[-2], x.shape[-1])
