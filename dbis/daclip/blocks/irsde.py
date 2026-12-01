"""IR-SDE (Luo et al., ICML 2023; utils/sde_utils.py IRSDE): the cosine theta schedule and the posterior sampler
(reverse_posterior). The same tensors, devices and order of operations as the authors, so the random draws and the
float32 rounding match."""
import math

import torch


class IRSDE:
    def __init__(self, max_sigma=50, T=100, eps=0.005, device="cpu"):
        self.T = T
        self.max_sigma = max_sigma / 255 if max_sigma >= 1 else max_sigma
        self.device = device
        n = T + 2                                         # cosine_theta_schedule(T, s=0.008)
        x = torch.linspace(0, n, n + 1, dtype=torch.float32)
        ac = torch.cos(((x / n) + 0.008) / (1 + 0.008) * math.pi * 0.5) ** 2
        ac = ac / ac[0]
        thetas = 1 - ac[1:-1]
        sigmas = torch.sqrt(self.max_sigma ** 2 * 2 * thetas)
        cs = torch.cumsum(thetas, dim=0) - thetas[0]
        self.dt = -1 / cs[-1] * math.log(eps)             # a CPU 0-dim tensor, as in the authors' code
        sigma_bars = torch.sqrt(self.max_sigma ** 2 * (1 - torch.exp(-2 * cs * self.dt)))
        self.thetas, self.sigmas = thetas.to(device), sigmas.to(device)
        self.thetas_cumsum, self.sigma_bars = cs.to(device), sigma_bars.to(device)
        self.mu = 0.0

    def noise_state(self, x):
        return x + torch.randn_like(x) * self.max_sigma

    def init_state_from_noise(self, xt, noise, t):
        A = torch.exp(self.thetas_cumsum[t] * self.dt)
        return (xt - self.mu - self.sigma_bars[t] * noise) * A + self.mu

    def optimum_step(self, xt, x0, t):
        A = torch.exp(-self.thetas[t] * self.dt)
        B = torch.exp(-self.thetas_cumsum[t] * self.dt)
        C = torch.exp(-self.thetas_cumsum[t - 1] * self.dt)
        term1 = A * (1 - C ** 2) / (1 - B ** 2)
        term2 = C * (1 - A ** 2) / (1 - B ** 2)
        return term1 * (xt - self.mu) + term2 * (x0 - self.mu) + self.mu

    def optimum_std(self, t):
        A = torch.exp(-2 * self.thetas[t] * self.dt)
        B = torch.exp(-2 * self.thetas_cumsum[t] * self.dt)
        C = torch.exp(-2 * self.thetas_cumsum[t - 1] * self.dt)
        var = (1 - A) * (1 - C) / (1 - B)
        mn = (1e-20 * self.dt).to(self.device)
        return (0.5 * torch.log(torch.clamp(var, min=mn))).exp() * self.max_sigma

    def posterior_step(self, xt, noise, t):
        x0 = self.init_state_from_noise(xt, noise, t)
        mean = self.optimum_step(xt, x0, t)
        return mean + self.optimum_std(t) * torch.randn_like(xt)
