"""The kernel prior of UFPNet (FKP, Liang et al., CVPR 2021; the authors' Flow_arch.py): a RealNVP flow of masked
affine couplings and batch norms that maps a code to a 19 x 19 blur kernel. Only the inverse (code -> kernel) is
used at test time, with the batch norms in eval mode (running statistics)."""
import torch
import torch.nn as nn


class LinearMaskedCoupling(nn.Module):
    def __init__(self, n, hidden, n_hidden, parity):
        super().__init__()
        self.register_buffer("mask", (torch.arange(n) % 2 == parity).float())
        s = [nn.Linear(n, hidden)]
        t = [nn.Linear(n, hidden)]
        for _ in range(n_hidden):
            s += [nn.Tanh(), nn.Linear(hidden, hidden)]
            t += [nn.ReLU(), nn.Linear(hidden, hidden)]
        s += [nn.Tanh(), nn.Linear(hidden, n)]
        t += [nn.ReLU(), nn.Linear(hidden, n)]
        self.s_net, self.t_net = nn.Sequential(*s), nn.Sequential(*t)

    def inverse(self, u):
        mu = u * self.mask
        return mu + (1 - self.mask) * (u * self.s_net(mu).exp() + self.t_net(mu))


class BatchNorm(nn.Module):
    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.log_gamma = nn.Parameter(torch.zeros(n))
        self.beta = nn.Parameter(torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def inverse(self, y):
        x_hat = (y - self.beta) * torch.exp(-self.log_gamma)
        return x_hat * torch.sqrt(self.running_var + self.eps) + self.running_mean


class KernelPrior(nn.Module):
    def __init__(self, n_blocks=5, input_size=19 ** 2, hidden_size=25, n_hidden=1, kernel_size=19, alpha=1e-6,
                 normalization=1):
        super().__init__()
        self.register_buffer("kernel_size", torch.ones(1) * kernel_size)
        self.register_buffer("alpha", torch.ones(1) * alpha)
        self.register_buffer("normalization", torch.ones(1) * normalization)
        self.register_buffer("base_dist_mean", torch.zeros(input_size))
        self.register_buffer("base_dist_var", torch.ones(input_size))
        mods = []
        for i in range(n_blocks):
            mods += [LinearMaskedCoupling(input_size, hidden_size, n_hidden, parity=1 - i % 2), BatchNorm(input_size)]
        self.net = nn.Sequential(*mods)
        self.ks = kernel_size

    def generate(self, u):
        """u [N, ks*ks] -> kernels [N, 1, ks, ks] (the authors' generate_k: inverse flow, then post_process)."""
        for m in reversed(self.net):
            u = m.inverse(u)
        x = u.view(u.shape[0], 1, self.ks, self.ks)
        return (torch.sigmoid(x) - self.alpha) / (1 - 2 * self.alpha) * self.normalization
