"""Octave convolution block of MSFS-Net (models/octconv.py, from d-li14/octconv.pytorch, and OctBlock of layers.py):
1x1 octave conv into high / low frequency halves, a 3x3 octave conv, a 1x1 octave conv back to one map, plus a 1x1
shortcut. BatchNorm in inference mode (running statistics), kept unfolded."""
import torch.nn as nn
import torch.nn.functional as F


class OctaveConv(nn.Module):
    def __init__(self, cin, cout, k, alpha_in, alpha_out, padding=0):
        super().__init__()
        lin, lout = int(alpha_in * cin), int(alpha_out * cout)
        hin, hout = cin - lin, cout - lout
        self.alpha_in, self.alpha_out = alpha_in, alpha_out

        def mk(i, o):
            return nn.Conv2d(i, o, k, 1, padding, bias=False)
        self.conv_l2l = None if alpha_in == 0 or alpha_out == 0 else mk(lin, lout)
        self.conv_l2h = None if alpha_in == 0 or alpha_out == 1 else mk(lin, hout)
        self.conv_h2l = None if alpha_in == 1 or alpha_out == 0 else mk(hin, lout)
        self.conv_h2h = None if alpha_in == 1 or alpha_out == 1 else mk(hin, hout)

    def forward(self, x):
        x_h, x_l = x if isinstance(x, tuple) else (x, None)
        x_h2h = self.conv_h2h(x_h)
        x_h2l = self.conv_h2l(F.avg_pool2d(x_h, 2, 2)) if self.alpha_out > 0 else None
        if x_l is None:
            return x_h2h, x_h2l
        x_l2l = self.conv_l2l(x_l) if self.alpha_out > 0 else None
        x_l2h = F.interpolate(self.conv_l2h(x_l), scale_factor=2.0, mode="nearest")
        if x_l2h.shape != x_h2h.shape:          # the authors' except branch: one zero column on the right
            x_l2h = F.pad(x_l2h, (0, 1))
        x_l = x_h2l + x_l2l if x_h2l is not None and x_l2l is not None else None
        return x_l2h + x_h2h, x_l


class Conv_BN_ACT(nn.Module):
    def __init__(self, cin, cout, k, alpha_in, alpha_out, padding=0):
        super().__init__()
        self.conv = OctaveConv(cin, cout, k, alpha_in, alpha_out, padding)
        self.bn_h = None if alpha_out == 1 else nn.BatchNorm2d(int(cout * (1 - alpha_out)))
        self.bn_l = None if alpha_out == 0 else nn.BatchNorm2d(int(cout * alpha_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x_h, x_l = self.conv(x)
        return self.act(self.bn_h(x_h)), (self.act(self.bn_l(x_l)) if x_l is not None else None)


class OctBlock(nn.Module):
    def __init__(self, inp, oup):
        super().__init__()
        self.oct1 = Conv_BN_ACT(inp, inp, 1, 0, 0.5)
        self.oct2 = Conv_BN_ACT(inp, inp, 3, 0.5, 0.5, padding=1)
        self.oct3 = Conv_BN_ACT(inp, oup, 1, 0.5, 0)
        self.conv = nn.Conv2d(inp, oup, 1)

    def forward(self, x):
        res = self.conv(x)
        xh, xl = self.oct2(self.oct1(x))
        return xh, xl, res + self.oct3((xh, xl))[0]
