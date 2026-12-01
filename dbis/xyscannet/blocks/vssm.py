"""The two vision state-space modules of XYScanNet (models/XYScanNetP.py): Intra_VSSM scans every row and every column
of the map (one Mamba shared by both), Inter_VSSM scans the row means and column means and gates the slices with them."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba import Mamba


class Intra_VSSM(nn.Module):
    def __init__(self, dim, vssm_expansion_factor, bias=False):
        super().__init__()
        hidden = int(dim * vssm_expansion_factor)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=bias)
        self.conv_input = nn.Conv2d(hidden, hidden, 1, bias=bias)
        self.fuse_out = nn.Conv2d(hidden, hidden, 1, bias=bias)
        self.mamba = Mamba(d_model=hidden // 2)

    def forward_core(self, x):
        B, C, H, W = x.shape
        xh, xv = torch.chunk(self.conv_input(x), 2, dim=1)
        fh = xh.permute(0, 2, 3, 1).reshape(B * H, W, C // 2)
        fv = xv.permute(0, 3, 2, 1).reshape(B * W, H, C // 2)
        if H == W:
            sh, sv = torch.chunk(self.mamba(torch.cat((fh, fv), 0)), 2, dim=0)
        else:
            sh, sv = self.mamba(fh), self.mamba(fv)
        sh = sh.view(B, H, W, C // 2).permute(0, 3, 1, 2)
        sv = sv.view(B, W, H, C // 2).permute(0, 3, 2, 1)
        return self.fuse_out(torch.cat((sh, sv), dim=1))

    def forward(self, x):
        x, x_ = self.dwconv(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.silu(x_) * self.forward_core(x))


class Inter_VSSM(nn.Module):
    def __init__(self, dim, vssm_expansion_factor, bias=False):
        super().__init__()
        hidden = int(dim * vssm_expansion_factor)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=bias)
        self.conv_input = nn.Conv2d(hidden, hidden, 1, bias=bias)
        self.fuse_out = nn.Conv2d(hidden, hidden, 1, bias=bias)
        self.mamba = Mamba(d_model=hidden // 2)

    def forward_core(self, x):
        B, C, H, W = x.shape
        xh, xv = torch.chunk(self.conv_input(x), 2, dim=1)
        fh = xh.permute(0, 2, 1, 3)                        # B, H, C/2, W
        fv = xv.permute(0, 3, 1, 2)                        # B, W, C/2, H
        sh = F.adaptive_avg_pool2d(fh, (fh.shape[2], 1))[..., 0]     # the authors' AdaptiveAvgPool2d((None, 1))
        sv = F.adaptive_avg_pool2d(fv, (fv.shape[2], 1))[..., 0]
        if H == W:
            sh, sv = torch.chunk(self.mamba(torch.cat((sh, sv), 0)), 2, dim=0)
        else:
            sh, sv = self.mamba(sh), self.mamba(sv)
        fh = (fh * torch.sigmoid(sh)[..., None]).permute(0, 2, 1, 3)
        fv = (fv * torch.sigmoid(sv)[..., None]).permute(0, 2, 3, 1)
        return self.fuse_out(torch.cat((fh, fv), dim=1))

    def forward(self, x):
        x, x_ = self.dwconv(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.silu(x_) * self.forward_core(x))
