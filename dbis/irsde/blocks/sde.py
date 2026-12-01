"""The IR-SDE schedule (codes/utils/sde_utils.py IRSDE._initialize, cosine schedule): thetas, sigmas, sigma_bars and
dt, computed on the CPU in float32 exactly as the authors (plain tensors, not module buffers, so nothing is stored in
the weights and a meta-device build works)."""
import math

import torch


def cosine_thetas(T, s=0.008):
    steps = T + 2 + 1
    x = torch.linspace(0, T + 2, steps, dtype=torch.float32)
    ac = torch.cos(((x / (T + 2)) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    return 1 - ac[1:-1]


def irsde_schedule(max_sigma=10, T=100, eps=0.005):
    """-> dict(max_sigma, thetas, sigmas, sigma_bars, dt): dt a 0-d float32 tensor, as in the authors' code."""
    ms = max_sigma / 255 if max_sigma >= 1 else max_sigma
    thetas = cosine_thetas(T)
    sigmas = torch.sqrt(ms ** 2 * 2 * thetas)
    cs = torch.cumsum(thetas, dim=0) - thetas[0]
    dt = -1 / cs[-1] * math.log(eps)
    sigma_bars = torch.sqrt(ms ** 2 * (1 - torch.exp(-2 * cs * dt)))
    return {"max_sigma": ms, "thetas": thetas, "sigmas": sigmas, "sigma_bars": sigma_bars, "dt": dt}
