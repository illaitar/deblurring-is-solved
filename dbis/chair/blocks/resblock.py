"""ResBlock of ChaIR (models/layers.py) and the EBlock / DBlock stages (models/ChaIR.py): num_res ResBlocks, the last
one with the channel attention and SFconv ("filter")."""
import torch.nn as nn

from .channel_attention import depth_channel_att
from .conv import BasicConv
from .sfconv import SFconv


class ResBlock(nn.Module):
    def __init__(self, in_channel, out_channel, filter=False):  # noqa: A002  (the authors' argument name)
        super().__init__()
        self.conv1 = BasicConv(in_channel, out_channel, kernel_size=3, stride=1, relu=True)
        self.conv2 = BasicConv(out_channel, out_channel, kernel_size=3, stride=1, relu=False)
        self.dyna_ch = depth_channel_att(in_channel) if filter else nn.Identity()
        self.sfconv = SFconv(in_channel) if filter else nn.Identity()
        self.proj = nn.Conv2d(out_channel, out_channel, 3, 1, 1, groups=out_channel)
        self.proj_act = nn.GELU()

    def forward(self, x):
        out = self.proj_act(self.proj(self.conv1(x)))
        out = self.conv2(self.sfconv(self.dyna_ch(out)))
        return out + x


class EBlock(nn.Module):
    def __init__(self, channel, num_res=8):
        super().__init__()
        self.layers = nn.Sequential(*[ResBlock(channel, channel) for _ in range(num_res - 1)],
                                    ResBlock(channel, channel, filter=True))

    def forward(self, x):
        return self.layers(x)


class DBlock(EBlock):
    """The decoder stage: the same layout as EBlock."""
