"""ExtendedMamba of EAMamba (models/module/mamba.py): in_proj, depthwise conv (2-D or 1-D), multi-direction selective
scan, LayerNorm, z gate, out_proj. Same parameter names as the authors; no random init (weights come from the file)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import selective_scan


class ExtendedMamba(nn.Module):
    def __init__(self, d_model, scan_transform, conv_2d=False, disable_z_branch=False, d_state=16, d_conv=4,
                 expand=2, dt_rank="auto", conv_bias=True, bias=False, **_):
        super().__init__()
        self.scan_transform = scan_transform
        self.scan_count = k = scan_transform.scan_count
        self.conv_2d = conv_2d
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.disable_z_branch = disable_z_branch
        di = self.d_inner
        self.in_proj = nn.Linear(d_model, di if disable_z_branch else 2 * di, bias=bias)
        if conv_2d:
            self.conv = nn.Conv2d(di, di, d_conv, padding=(d_conv - 1) // 2, groups=di, bias=conv_bias)
        else:
            self.conv = nn.Conv1d(di, di, d_conv, padding=d_conv - 1, groups=di, bias=conv_bias)
        self.act = nn.SiLU()
        self.out_norm = nn.LayerNorm(di)
        self.out_proj = nn.Linear(di, d_model, bias=bias)
        ds = di // k if scan_transform.merge_method == "concate" else di
        self.x_proj_weight = nn.Parameter(torch.empty(k, self.dt_rank + 2 * d_state, ds))
        self.dt_projs_weight = nn.Parameter(torch.empty(k, ds, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(k, ds))
        self.A_logs = nn.Parameter(torch.empty(k * ds, d_state))
        self.Ds = nn.Parameter(torch.empty(k * ds))

    def forward(self, hidden_states, x_size):
        batch, seqlen, _ = hidden_states.shape
        h, w = x_size
        xz = (self.in_proj.weight @ hidden_states.reshape(-1, hidden_states.shape[-1]).t())
        xz = xz.view(-1, batch, seqlen).permute(1, 0, 2)                      # d (b l) -> b d l
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias.to(xz.dtype)[:, None]
        x, z = (xz, None) if self.disable_z_branch else xz.chunk(2, dim=1)
        if self.conv_2d:
            x = self.conv(x.reshape(batch, -1, h, w)).reshape(batch, -1, h * w)
        else:
            x = self.conv(x)[..., :seqlen]
        x = self.act(x)

        x = self.scan_transform.apply_scan_transform(x, x_size)              # b k d l
        k = self.scan_count
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", x, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(batch, k, -1, seqlen), self.dt_projs_weight)
        y = selective_scan(x.float().view(batch, -1, seqlen), dts.contiguous().float().view(batch, -1, seqlen),
                           -torch.exp(self.A_logs.float()).view(-1, self.d_state),
                           Bs.float().view(batch, k, -1, seqlen), Cs.float().view(batch, k, -1, seqlen),
                           self.Ds.float().view(-1), self.dt_projs_bias.float().view(-1)).view(batch, k, -1, seqlen)
        y = self.scan_transform.restore_scan_transform(y, x_size)

        y = self.out_norm(y.transpose(1, 2))
        if z is not None:
            y = y * F.silu(z.transpose(1, 2))
        return self.out_proj(y)
