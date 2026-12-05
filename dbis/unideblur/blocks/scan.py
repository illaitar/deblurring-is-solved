"""Selective scan of Mamba (selective_scan_fn of mamba_ssm, the CUDA kernel the authors call) in plain PyTorch; the
same file as dbis/evssm/blocks/scan.py.

h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t,   y_t = C_t . h_t + D u_t,   delta = softplus(delta + delta_bias).
The sequence is cut into chunks of T steps. Inside a chunk the states come from one batched matmul with the decay
matrix exp(cs_t - cs_s) (s <= t, cs = cumulative sum of delta A), between chunks the last state is carried on.
Always computed in float32 (autocast off), as the kernel does."""
import torch
import torch.nn.functional as F


def selective_scan(u, delta, A, B, C, D, delta_bias, max_elems=2 ** 27):
    """u, delta (b, d, L); A (d, n); B, C (b, 1, n, L); D, delta_bias (d,) -> y (b, d, L) float32."""
    with torch.autocast(u.device.type, enabled=False):
        u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float()[:, 0], C.float()[:, 0]
        b, d, L = u.shape
        n = A.shape[1]
        delta = F.softplus(delta + delta_bias.float()[:, None])
        T = 16
        while T < L and b * d * n * (2 * T) ** 2 <= max_elems:
            T *= 2
        T = min(T, L)
        tril = torch.ones(T, T, dtype=torch.bool, device=u.device).tril()
        h = u.new_zeros(b, d, n)
        du = delta * u
        ys = []
        for s in range(0, L, T):
            dt = delta[..., s:s + T]
            t = dt.shape[-1]
            cs = (dt[:, :, None, :] * A[None, :, :, None]).cumsum(-1)               # (b, d, n, t)
            xb = du[:, :, None, s:s + T] * B[:, None, :, s:s + T]                   # (b, d, n, t)
            seg = (cs[..., :, None] - cs[..., None, :]).masked_fill(~tril[:t, :t], float("-inf"))
            hs = (seg.exp() @ xb[..., None])[..., 0] + cs.exp() * h[..., None]     # (b, d, n, t)
            ys.append(torch.einsum("bdnt,bnt->bdt", hs, C[..., s:s + T]))
            h = hs[..., -1]
        return torch.cat(ys, -1) + D.float()[:, None] * u
