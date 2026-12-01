"""The selective scan of mamba_ssm (selective_scan_fn) in plain PyTorch (copied from dbis/eamamba/blocks/scan.py; only selective_scan is used here)."""
import math

import torch
import torch.nn.functional as F


class ScanTransform:
    """Reorders (B, C, L) into scan_count sequences and back, as the authors' ScanTransform. Only scan_type None and
    'diagonal' (the released checkpoints) are implemented. Indices are built on first use per size and device."""

    def __init__(self, scan_type, scan_count, merge_method):
        assert scan_type in (None, "diagonal"), f"scan type {scan_type} not ported"
        assert scan_count in (1, 2, 4, 8)
        self.scan_type, self.scan_count, self.merge_method = scan_type, scan_count, merge_method
        self._cache = {}

    def _entry(self, size, device):
        key = (tuple(size), str(device))
        if key not in self._cache:
            h, w = size
            i = torch.arange(h).view(-1, 1).expand(h, w)
            j = torch.arange(w).view(1, -1).expand(h, w)
            # diagonal_scan: anti-diagonals i + j in order, each from the smallest row up
            idx = torch.argsort(((i + j) * h + i).reshape(-1))
            self._cache[key] = (idx.to(device), torch.argsort(idx).to(device))
        return self._cache[key]

    def tensor_reorder(self, x, size):
        if self.scan_count == 1:
            return x
        if self.merge_method == "add":
            x = x.repeat(1, self.scan_count, 1)
        H, W = size
        B, C, L = x.shape
        out = []
        for i, s in enumerate(torch.split(x, C // self.scan_count, dim=1)):
            if i % 4 in (2, 3):
                if self.scan_type is None or i >= 4:
                    s = s.view(B, -1, H, W).permute(0, 1, 3, 2).reshape(B, -1, L)
                else:
                    s = torch.flip(s.view(B, -1, H, W), (3,)).reshape(B, -1, L)
            if i % 2 == 1:
                s = torch.flip(s, (2,))
            out.append(s)
        return torch.stack(out, dim=1)

    def tensor_restore(self, x, size):
        if self.scan_count == 1:
            return x
        H, W = size
        B, _, C, L = x.shape
        out = []
        for i, s in enumerate(torch.split(x, 1, dim=1)):
            if i % 2 == 1:
                s = torch.flip(s, (3,))
            if i % 4 in (2, 3):
                if self.scan_type is None or i >= 4:
                    s = s.view(B, 1, C, W, H).permute(0, 1, 2, 4, 3).reshape(B, 1, C, L)
                else:
                    s = torch.flip(s.view(B, 1, C, H, W), (4,)).reshape(B, 1, C, L)
            out.append(s)
        x = torch.cat(out, dim=1)
        if self.merge_method == "add":
            return x.view(B, self.scan_count, C, L).sum(dim=1)
        return x.view(B, self.scan_count, C, L).reshape(B, self.scan_count * C, L)

    def apply_scan_transform(self, x, size):
        x = self.tensor_reorder(x, size)
        if self.scan_type is None:
            return x
        idx, _ = self._entry(size, x.device)
        if self.scan_count == 8:
            x[:, :4, ...] = x[:, :4, :, idx]
            return x
        return x[:, :, :, idx]

    def restore_scan_transform(self, x, size):
        if self.scan_type is not None:
            _, inv = self._entry(size, x.device)
            if self.scan_count == 8:
                x[:, :4, ...] = x[:, :4, :, inv]
            else:
                x = x[:, :, :, inv]
        return self.tensor_restore(x, size)


def selective_scan(u, delta, A, B, C, D, delta_bias, delta_softplus=True):
    """mamba_ssm selective_scan_fn(u, delta, A, B, C, D, z=None, delta_bias, delta_softplus) for real A (d, n) and
    grouped B, C (b, g, n, L): x_l = exp(dt_l A) x_{l-1} + dt_l B_l u_l, y_l = <x_l, C_l> + D u_l (float32).
    Two-level scan: the sequence is cut into chunks of ~sqrt(L) tokens; the recurrence runs inside all chunks at once
    from a zero state, the chunk end states are carried across chunks, and the carried state times the running decay
    is added back. Same result as the sequential scan up to float32 rounding."""
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[:, None]
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, L = u.shape
    g, n = B.shape[1], A.shape[1]
    hd = d // g
    T = max(1, math.isqrt(L))
    nc = -(-L // T)
    pad = nc * T - L
    du = delta * u
    if pad:                                  # dt = 0 at the padded tail: decay 1, no input
        delta, du = F.pad(delta, (0, pad)), F.pad(du, (0, pad))
        B, C = F.pad(B.float(), (0, pad)), F.pad(C.float(), (0, pad))
    dt = delta.view(b, g, hd, nc, T)
    du = du.view(b, g, hd, nc, T)
    Bc = B.float().reshape(b, g, 1, n, nc, T)
    Cc = C.float().reshape(b, g, 1, n, nc, T)
    Ag = A.float().view(g, hd, 1, n)
    y = u.new_empty(b, g, hd, nc, T)
    h = u.new_zeros(b, g, hd, nc, n)
    P = u.new_ones(b, g, hd, nc, n)
    for i in range(T):                       # inside every chunk, from a zero state
        dA = torch.exp(dt[..., i, None] * Ag)
        h = dA * h + du[..., i, None] * Bc[..., i].transpose(-1, -2)
        P = P * dA
        y[..., i] = (h * Cc[..., i].transpose(-1, -2)).sum(-1)
    Hp = torch.empty_like(h)                 # state entering each chunk
    H = u.new_zeros(b, g, hd, n)
    for c in range(nc):
        Hp[:, :, :, c] = H
        H = P[:, :, :, c] * H + h[:, :, :, c]
    P = u.new_ones(b, g, hd, nc, n)
    for i in range(T):                       # add the carried state, decayed to each token
        P = P * torch.exp(dt[..., i, None] * Ag)
        y[..., i] += (P * Hp * Cc[..., i].transpose(-1, -2)).sum(-1)
    y = y.reshape(b, d, nc * T)[..., :L]
    return y + u * D.float()[:, None]
