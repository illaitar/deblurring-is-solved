"""SS2D and ResSS2D of util_basicblock.py: a one-direction visual state space scan over the whole map (row by row,
L = H * W). In UniDeblur both get patch_size None (EVSBlock passes its patch as `patch=`, which SS2D swallows in
**kwargs), so the scan always covers the whole feature map (whole frame in the U-Net, one patch in the kernel branch).
The mamba_ssm CUDA kernel becomes blocks/scan.py. Names and shapes as the authors' (K = 1 scan direction)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import selective_scan


class SS2D(nn.Module):
    def __init__(self, d_model, d_state=8, d_conv=3, expand=2.0, bias=False, conv_bias=True):
        super().__init__()
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        r = self.dt_rank + 2 * d_state
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner,
                                bias=conv_bias)
        self.act = nn.GELU()
        self.x_proj_weight = nn.Parameter(torch.empty(1, r, self.d_inner))
        self.x_conv = nn.Conv1d(r, r, 7, padding=3, groups=r)
        self.dt_projs_weight = nn.Parameter(torch.empty(1, self.d_inner, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(1, self.d_inner))
        self.A_logs = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.Ds = nn.Parameter(torch.empty(self.d_inner))
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward_core(self, x):
        B, _, H, W = x.shape
        L = H * W
        xs = x.view(B, 1, -1, L)
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)
        x_dbl = self.x_conv(x_dbl.squeeze(1)).unsqueeze(1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.reshape(B, 1, -1, L), self.dt_projs_weight)
        return selective_scan(xs.float().view(B, -1, L), dts.contiguous().float().view(B, -1, L),
                              -torch.exp(self.A_logs.float()).view(-1, self.d_state),
                              Bs.float().view(B, 1, -1, L), Cs.float().view(B, 1, -1, L),
                              self.Ds.float().view(-1), self.dt_projs_bias.float().view(-1))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        B, H, W, _ = x.shape
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        y = self.forward_core(x).transpose(1, 2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y) * F.gelu(z)
        return self.out_proj(y).permute(0, 3, 1, 2)


class ResSS2D(SS2D):
    """SS2D with a residual: the blocks of UniDeblur-L's kernel branch (on the spectra of the patches)."""

    def forward(self, x):
        return super().forward(x) + x
