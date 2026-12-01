"""SS2D of MVSSM (basicsr/archs/mamba.py): one selective scan (Mamba) over a flattened sequence, and the diagonal scan
order (basicsr/archs/scan.py, ScanTransform('diagonal', 1, 'add')). The authors call mamba-ssm's CUDA selective_scan_fn;
here the same recurrence h_l = exp(delta_l A) h_{l-1} + delta_l B_l u_l, y_l = C_l h_l + D u_l is evaluated with a
parallel (Hillis-Steele) prefix scan in plain PyTorch, one sequence at a time (float32, rounding order differs)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(u, delta, A, B, C, D, delta_bias):
    """u, delta (b, d, l); A (d, n); B, C (b, n, l); D, delta_bias (d,) -> y (b, d, l), float32."""
    out = []
    for i in range(u.shape[0]):
        dt = F.softplus(delta[i] + delta_bias[:, None])                       # (d, l)
        a = torch.exp(dt[:, :, None] * A[:, None, :])                         # (d, l, n)
        h = (dt * u[i])[:, :, None] * B[i].t()[None]                          # (d, l, n)
        L = h.shape[1]
        k = 1
        while k < L:
            h = torch.cat([h[:, :k], torch.addcmul(h[:, k:], a[:, k:], h[:, :-k])], 1)
            if 2 * k < L:
                a = torch.cat([a[:, :k], a[:, k:] * a[:, :-k]], 1)
            k *= 2
        y = torch.einsum("dln,nl->dl", h, C[i])
        out.append(y + u[i] * D[:, None])
        del a, h
    return torch.stack(out)


class SS2D(nn.Module):
    """Parameters as the authors store them (K = 1 direction): x_proj_weight (1, r + 2n, d_inner), x_conv (depthwise
    Conv1d 7), dt_projs_weight (1, d_inner, r), dt_projs_bias (1, d_inner), A_logs (d_inner, n), Ds (d_inner)."""

    def __init__(self, d_model, d_state=8, expand=2.0):
        super().__init__()
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        r2n = self.dt_rank + 2 * d_state
        self.x_proj_weight = nn.Parameter(torch.empty(1, r2n, self.d_inner))
        self.x_conv = nn.Conv1d(r2n, r2n, kernel_size=7, padding=3, groups=r2n)
        self.dt_projs_weight = nn.Parameter(torch.empty(1, self.d_inner, self.dt_rank))
        self.dt_projs_bias = nn.Parameter(torch.empty(1, self.d_inner))
        self.A_logs = nn.Parameter(torch.empty(self.d_inner, d_state))
        self.Ds = nn.Parameter(torch.empty(self.d_inner))

    def forward(self, x):
        """x (b, d_inner, l) -> (b, d_inner, l)."""
        b, c, L = x.shape
        x_dbl = torch.einsum("b k d l, k c d -> b k c l", x.view(b, 1, -1, L), self.x_proj_weight)
        x_dbl = self.x_conv(x_dbl.squeeze(1)).unsqueeze(1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(b, 1, -1, L), self.dt_projs_weight)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        return selective_scan(x.float().view(b, -1, L), dts.contiguous().float().view(b, -1, L), As,
                              Bs.float()[:, 0], Cs.float()[:, 0], self.Ds.float(), self.dt_projs_bias.float().view(-1))


_DIAG = {}


def diagonal_index(h, w, device):
    """The authors' diagonal_scan order (anti-diagonals i + j = s, each from the top row down) and its inverse."""
    key = (h, w, str(device))
    if key not in _DIAG:
        i = torch.arange(h, device=device).view(h, 1).expand(h, w)
        j = torch.arange(w, device=device).view(1, w).expand(h, w)
        order = torch.argsort(((i + j) * h + i).reshape(-1))
        _DIAG[key] = (order, torch.argsort(order))
    return _DIAG[key]
