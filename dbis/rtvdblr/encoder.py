"""The encoder of RT-VDBLR: the two input convs (current frame; the four neighbours and the previous output) and the
hourglasses of the multi-task units. The full network (net.py) subclasses it, so the weights keep their names."""
import torch
import torch.nn as nn

from .blocks.hourglass import HG


class RTVDBLREncoder(nn.Module):
    """forward(x (n, 3, h, w) in [0, 1], h and w multiples of 4) -> [base conv (ch, 1), first unit enc1 (ch, 1),
    enc2 (ch, 1/2), enc3 (2 ch, 1/4)], the frame standing for all five inputs and the previous output (a static
    clip). The defaults are the authors' MTU2 (config_MTU2: ch 26, 8 residual blocks, 2 units)."""

    def __init__(self, ch=26, RB_num=8, HG_num=2, **_):
        super().__init__()
        self.base_conv = nn.Sequential(nn.Conv2d(3, ch, 3, 1, 1), nn.ReLU())
        self.inp_prev_conv = nn.Sequential(nn.Conv2d(15, ch, 3, 1, 1), nn.ReLU())
        self.HGs = nn.ModuleList([HG(ch_in=ch * 2, ch_out=ch, ch=ch, RB_num=RB_num) for _ in range(HG_num)])
        self.feature_info = [{"num_chs": ch, "reduction": 1, "module": "base_conv"},
                             {"num_chs": ch, "reduction": 1, "module": "HGs.0.enc1"},
                             {"num_chs": ch, "reduction": 2, "module": "HGs.0.enc2"},
                             {"num_chs": ch * 2, "reduction": 4, "module": "HGs.0.enc3"}]

    def stem(self, i_pp, i_p, i_c, i_n, i_nn, r_prev):
        base = self.base_conv(i_c)
        return base, torch.cat((base, self.inp_prev_conv(torch.cat((i_pp, i_p, r_prev, i_n, i_nn), 1))), 1)

    def forward(self, x):
        base, n = self.stem(x, x, x, x, x, x)
        return [base, *self.HGs[0].encode(n)]
