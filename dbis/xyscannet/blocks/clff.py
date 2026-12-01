"""CLFF (models/XYScanNetP.py): cross-level feature fusion, the other two levels weighted by sigmoid(KL divergence of
their log-sigmoid maps to this level's, a scalar per pair, mean reduction as F.kl_div's default)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLFF(nn.Module):
    def __init__(self, dim, dim_n1, dim_n2, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, 1, bias=bias)
        self.conv_n1 = nn.Conv2d(dim_n1, dim, 1, bias=bias)
        self.conv_n2 = nn.Conv2d(dim_n2, dim, 1, bias=bias)
        self.fuse_out1 = nn.Conv2d(dim * 2, dim, 1, bias=bias)

    def forward(self, x, n1, n2):
        x_, n1_, n2_ = self.conv(x), self.conv_n1(n1), self.conv_n2(n2)
        t = F.logsigmoid(x_)
        g1 = torch.sigmoid(F.kl_div(F.logsigmoid(n1_), t, log_target=True))
        g2 = torch.sigmoid(F.kl_div(F.logsigmoid(n2_), t, log_target=True))
        return self.fuse_out1(torch.cat((x_, g1 * n1_ + g2 * n2_), dim=1))
