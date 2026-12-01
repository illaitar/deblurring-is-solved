"""The motion-adaptive separable kernel of MISCFilter (models/MISCKernel_cuda.py kernel_Kernel_updateOutput, a CuPy
kernel) in plain PyTorch: the same index arithmetic, clamping and bilinear weights (the benchmark ran this same port,
nb_special.py misc_kernel_ref, also on the GPU)."""
import torch


def misc_kernel(inp, vertical, horizontal, offset_x, offset_y, weight):
    """inp (B, C, H + K - 1, W + K - 1) replicate-padded; vertical / horizontal (B, K, H, W); offsets, weight
    (B, K*K, H, W) -> (B, C, H, W). Computed in float32."""
    dt = inp.dtype
    inp, vertical, horizontal, offset_x, offset_y, weight = (
        t.float() for t in (inp, vertical, horizontal, offset_x, offset_y, weight))
    B, Cc, Hin, Win = inp.shape
    K, H, W_ = vertical.shape[1], vertical.shape[2], vertical.shape[3]
    half = (K - 1) // 2
    ys = torch.arange(H, device=inp.device, dtype=inp.dtype).view(1, H, 1)
    xs = torch.arange(W_, device=inp.device, dtype=inp.dtype).view(1, 1, W_)
    flat = inp.reshape(B, Cc, Hin * Win)

    def at(yi, xi):
        idx = (yi * Win + xi).view(B, 1, H * W_).expand(B, Cc, H * W_)
        return flat.gather(2, idx).view(B, Cc, H, W_)

    out = inp.new_zeros(B, Cc, H, W_)
    for fy in range(K):
        for fx in range(K):
            k = fy * K + fx
            px_raw = offset_y[:, k] + xs + fx - half + 1          # delta_x = offset_y (as in the CUDA source)
            py_raw = offset_x[:, k] + ys + fy - half + 1
            px = px_raw.clamp(0, Win - 1)
            py = py_raw.clamp(0, Hin - 1)
            left = px_raw.floor().long()
            top = py_raw.floor().long()
            right = (left + 1).clamp(0, Win - 1)
            bottom = (top + 1).clamp(0, Hin - 1)
            left = left.clamp(0, Win - 1)
            top = top.clamp(0, Hin - 1)
            wl, wr = 1 + (left - px), 1 - (right - px)
            wt, wb = 1 + (top - py), 1 - (bottom - py)
            val = (at(top, left) * (wl * wt)[:, None] + at(top, right) * (wr * wt)[:, None]
                   + at(bottom, left) * (wl * wb)[:, None] + at(bottom, right) * (wr * wb)[:, None])
            out += val * (vertical[:, fy] * horizontal[:, fx] * weight[:, k])[:, None]
    return out.to(dt)
