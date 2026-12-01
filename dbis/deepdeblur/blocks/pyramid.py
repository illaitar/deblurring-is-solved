"""The input pyramid of DeepDeblur's demo: skimage.transform.pyramid_gaussian(downscale=2) on the 0..255 image, in
torch: gaussian_filter with sigma 2/3, truncate 4 (7 taps), scipy 'reflect' (edge sample repeated), then the mean of
each 2x2 block (order-1 resize of an even-sized image). Same code as the benchmark adapter (nb_classic.gauss_reduce)."""
import torch
import torch.nn.functional as F


def gauss_reduce(x):
    sigma = 2.0 * 2 / 6.0
    r = int(4.0 * sigma + 0.5)
    t = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).to(device=x.device, dtype=x.dtype)
    c = x.shape[1]

    def sym(v, dim):
        n = v.shape[dim]
        idx = torch.cat([torch.arange(r - 1, -1, -1), torch.arange(n), torch.arange(n - 1, n - 1 - r, -1)]).to(v.device)
        return v.index_select(dim, idx)

    v = sym(sym(x, 2), 3)
    v = F.conv2d(v, k.view(1, 1, -1, 1).expand(c, 1, -1, 1).contiguous(), groups=c)
    v = F.conv2d(v, k.view(1, 1, 1, -1).expand(c, 1, 1, -1).contiguous(), groups=c)
    return F.avg_pool2d(v, 2)
