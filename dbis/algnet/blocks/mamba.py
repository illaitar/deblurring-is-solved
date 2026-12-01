"""Mamba v1 block (Gu and Dao 2023, mamba_ssm.modules.mamba_simple.Mamba, mamba-ssm 2.2.2) in plain PyTorch: the
forward of its fused CUDA path (mamba_inner_fn: causal depthwise conv1d + SiLU, x_proj, dt_proj, selective scan with
softplus(dt + bias), D skip, SiLU(z) gate, out_proj). Same parameter names as the authors' module."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(u, dt, A, B, C, D, z, mem=2 ** 25):
    """x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l, y_l = <x_l, C_l> + D u_l, out = y * silu(z).
    u, dt, z: (b, d, L), dt already softplus(dt + bias); A: (d, n); B, C: (b, n, L). float32.
    The recurrence is a linear scan: inside a block of T tokens it is solved by doubling (Hillis-Steele, log2 T steps
    of whole-tensor ops, products of decays <= 1 only), the state is carried from block to block."""
    b, d, L = u.shape
    n = A.shape[1]
    T = int(max(1, min(L, mem // max(1, b * d * n))))
    h = u.new_zeros(b, d, 1, n)
    ys = []
    for s in range(0, L, T):
        e = min(s + T, L)
        t = e - s
        dts = dt[:, :, s:e]
        a = torch.exp(dts.unsqueeze(-1) * A[None, :, None, :])                                   # b d t n
        x = (dts * u[:, :, s:e]).unsqueeze(-1) * B[:, :, s:e].transpose(1, 2).unsqueeze(1)      # b d t n
        k = 1
        while k < t:
            x = torch.cat([x[:, :, :k], torch.addcmul(x[:, :, k:], a[:, :, k:], x[:, :, :-k])], 2)
            a = torch.cat([a[:, :, :k], a[:, :, k:] * a[:, :, :-k]], 2)
            k *= 2
        x = torch.addcmul(x, a, h)
        h = x[:, :, -1:]
        ys.append((x * C[:, :, s:e].transpose(1, 2).unsqueeze(1)).sum(-1))
        del a, x
    y = torch.cat(ys, -1) + u * D[:, None]
    return y * F.silu(z)


class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        self.A_log = nn.Parameter(torch.zeros(self.d_inner, d_state))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, hs):
        """hs (b, L, d_model) float32 -> (b, L, d_model)."""
        L = hs.shape[1]
        xz = F.linear(hs, self.in_proj.weight).transpose(1, 2)                  # b 2d L
        x, z = xz.chunk(2, dim=1)
        x = F.silu(self.conv1d(x)[..., :L])
        x_dbl = F.linear(x.transpose(1, 2), self.x_proj.weight)                 # b L (r + 2n)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(F.linear(dt, self.dt_proj.weight).transpose(1, 2) + self.dt_proj.bias[:, None])
        A = -torch.exp(self.A_log.float())
        y = selective_scan(x, dt, A, B.transpose(1, 2), C.transpose(1, 2), self.D.float(), z)
        return F.linear(y.transpose(1, 2), self.out_proj.weight)
