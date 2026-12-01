"""The Mamba layer of XYScanNet (models/XYScanNetP.py `Mamba`, borrowed by the authors from state-spaces/mamba) in plain
PyTorch: the causal depthwise conv1d, the input-dependent projections and the selective scan of mamba_ssm
(selective_scan_ref arithmetic, x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l, y_l = <x_l, C_l> + D u_l, gated by silu(z)),
run block-wise in time instead of the CUDA kernel. Inference only (no step / cache)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(u, delta, A, B, C, D, z, delta_bias, mem=2 ** 24):
    """u, delta, z (b, d, l); A (d, n); B, C (b, n, l); D, delta_bias (d,) -> (b, d, l) in u's dtype."""
    dtype_in = u.dtype
    u, delta = u.float(), F.softplus(delta.float() + delta_bias.float()[:, None])
    b, d, L = u.shape
    A = A.float()
    n = A.shape[1]
    Bt, Ct = B.float().transpose(1, 2).unsqueeze(1), C.float().transpose(1, 2).unsqueeze(1)   # b 1 l n
    T = int(max(1, min(L, mem // max(1, b * d * n))))
    x = u.new_zeros(b, d, n)
    ys = []
    for s in range(0, L, T):
        e = min(s + T, L)
        dt = delta[:, :, s:e]
        dA = torch.exp(dt.unsqueeze(-1) * A[None, :, None, :]).permute(2, 0, 1, 3).contiguous()          # t b d n
        dBu = ((dt * u[:, :, s:e]).unsqueeze(-1) * Bt[:, :, s:e]).permute(2, 0, 1, 3).contiguous()       # t b d n
        xs = torch.empty_like(dA)
        for i in range(e - s):
            x = torch.addcmul(dBu[i], dA[i], x, out=xs[i])
        ys.append((xs.permute(1, 2, 0, 3) * Ct[:, :, s:e]).sum(-1))                                      # b d t
        x = xs[-1].clone()
    y = torch.cat(ys, -1) + u * D.float()[:, None]
    return (y * F.silu(z.float())).to(dtype_in)


class Mamba(nn.Module):
    """Same parameters and names as the authors' Mamba (d_state 16, d_conv 4, expand 2, dt_rank ceil(d_model / 16),
    no Linear biases). Built without the random dt / A initialisation (weights always come from the checkpoint)."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.D = nn.Parameter(torch.empty(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, h):
        """h (B, L, d_model) -> (B, L, d_model)."""
        L = h.shape[1]
        xz = self.in_proj(h).transpose(1, 2)                          # b 2d l
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :L])
        x_dbl = self.x_proj(x.transpose(1, 2))                        # b l (r + 2n)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight).transpose(1, 2)        # b d l (bias added in the scan, as the authors)
        y = selective_scan(x, dt, -torch.exp(self.A_log.float()), B.transpose(1, 2), C.transpose(1, 2),
                           self.D, z, self.dt_proj.bias)
        return self.out_proj(y.transpose(1, 2))
