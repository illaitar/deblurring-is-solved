"""Motion compensation of RT-VDBLR (authors' models/utils.py FM and warp, and the FlowNet2 correlation layer of
models/archs/correlation_package, compiled CUDA there, plain PyTorch here)."""
import torch
import torch.nn.functional as F


def correlation(f1, f2, D):
    """FlowNet2 correlation, kernel 1, strides 1, pad = max displacement = D:
    out[:, (dy + D) * (2D + 1) + (dx + D)] = mean_c f1 * f2 shifted by (dy, dx), zero outside."""
    f1, f2 = f1.float(), f2.float()
    c, h, w = f1.shape[1:]
    f2p = F.pad(f2, (D, D, D, D))
    k = 2 * D + 1
    # (b, c, k*k, h, w): every shift of f2
    sh = torch.stack([f2p[:, :, dy:dy + h, dx:dx + w] for dy in range(k) for dx in range(k)], 2)
    # the CUDA kernel's sum: s = fma(f1[c], f2[c], s) over c in order, float32; fma emulated in float64 (exact
    # product, one rounding), so the argmax below sees the same values
    s = torch.zeros_like(sh[:, 0])
    for ci in range(c):
        s = (f1[:, ci, None].double() * sh[:, ci].double() + s.double()).float()
    return s * torch.tensor(1.0 / c, dtype=torch.float32, device=s.device)


def warp(x, flow):
    """Backward warp with a flow in pixels (bilinear, zeros, align_corners), as the authors' warp()."""
    b, _, h, w = flow.shape
    gx = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, 1, w).expand(b, -1, h, -1)
    gy = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, 1, h, 1).expand(b, -1, -1, w)
    grid = torch.cat([gx, gy], 1)
    flow = torch.cat([flow[:, 0:1] / ((x.size(3) - 1.0) / 2.0), flow[:, 1:2] / ((x.size(2) - 1.0) / 2.0)], 1)
    return F.grid_sample(x, (grid + flow).permute(0, 2, 3, 1), mode="bilinear", padding_mode="zeros",
                         align_corners=True)


def match_flow(f1, f2, pool, D=10, scale=4):
    """Integer flow from the argmax of the pooled correlation of the L2-normalised features (authors' FM), upsampled
    nearest by `scale` and multiplied by it."""
    c = f1.shape[1]
    corr = c * correlation(F.normalize(f1, p=2, dim=1), F.normalize(f2, p=2, dim=1), D)
    idx = torch.argmax(pool(corr), dim=1).float()
    k = 2 * D + 1
    y = (idx // k) - D
    x = (idx % k) - D
    flow = torch.stack((x, y), 1)
    return F.interpolate(flow, scale_factor=scale, mode="nearest") * scale
