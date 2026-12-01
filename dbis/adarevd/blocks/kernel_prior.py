"""UFPNet's blur-kernel branch: the kernel-code estimator (authors' my_module.code_extra_mean_var) and the
normalising-flow kernel prior (Flow_arch.KernelPrior, FKP; only the inverse pass is used at test time)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(), nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return self.body(x) + x


class EncodingBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.Conv_head = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.ResBlock1 = ResBlock(out_ch)
        self.ResBlock2 = ResBlock(out_ch)
        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x):
        skip = F.relu(self.ResBlock2(self.ResBlock1(self.Conv_head(x))))
        return self.downsample(skip), skip


class ConvMid(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.ReLU()]
        for _ in range(4):
            layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.ReLU()]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class DecodingBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.Conv_t = nn.ConvTranspose2d(in_ch, out_ch, 3, stride=2, padding=1)
        self.Conv_head = nn.Conv2d(out_ch * 2, out_ch, 3, padding=1)
        self.ResBlock1 = ResBlock(out_ch)
        self.ResBlock2 = ResBlock(out_ch)

    def forward(self, x, skip):
        x = self.Conv_t(x, output_size=list(skip.shape))
        x = self.Conv_head(torch.cat([x, skip], dim=1))
        return F.relu(self.ResBlock2(self.ResBlock1(x)))


class ConvTailMeanVar(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()
        self.mean = nn.Sequential(nn.Conv2d(in_ch, in_ch, 3, padding=1), nn.ReLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.var = nn.Sequential(nn.Conv2d(in_ch, in_ch, 3, padding=1), nn.ReLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1),
                                 nn.Sigmoid())
        self.kernel_size = kernel_size

    def forward(self, x):
        k = self.kernel_size
        mean = F.softmax(self.mean(x), dim=-3)                 # nn.Softmax2d
        var = self.var(x)
        mean = mean.reshape(mean.shape[0], k, k, mean.shape[2] * mean.shape[3]).permute(0, 3, 1, 2)
        var = var.reshape(var.shape[0], k, k, var.shape[2] * var.shape[3]).permute(0, 3, 1, 2)
        var = var.mean(dim=[2, 3], keepdim=True).repeat(1, 1, k, k)
        return mean, var


class KernelCode(nn.Module):
    """x [B, 3, H, W] -> kernel code mean and variance, each [B, H*W, k, k]."""

    def __init__(self, kernel_size=19):
        super().__init__()
        self.kernel_size = kernel_size
        self.Encoding_Block1 = EncodingBlock(3, 64)
        self.Encoding_Block2 = EncodingBlock(64, 128)
        self.Conv_mid = ConvMid(128, 256)
        self.Decoding_Block1 = DecodingBlock(256, 128)
        self.Decoding_Block2 = DecodingBlock(128, 64)
        self.Conv_tail = ConvTailMeanVar(64, kernel_size * kernel_size, kernel_size)

    def forward(self, x):
        x, skip1 = self.Encoding_Block1(x)
        x, skip2 = self.Encoding_Block2(x)
        x = self.Decoding_Block2(self.Decoding_Block1(self.Conv_mid(x), skip2), skip1)
        return self.Conv_tail(x)


def _mlp(n_in, hidden, n_hidden, act):
    layers = [nn.Linear(n_in, hidden)]
    for _ in range(n_hidden):
        layers += [act(), nn.Linear(hidden, hidden)]
    layers += [act(), nn.Linear(hidden, n_in)]
    return nn.Sequential(*layers)


class LinearMaskedCoupling(nn.Module):
    def __init__(self, input_size, hidden_size, n_hidden, parity):
        super().__init__()
        self.register_buffer("mask", (torch.arange(input_size) % 2 == parity).float())
        self.s_net = _mlp(input_size, hidden_size, n_hidden, nn.Tanh)
        self.t_net = _mlp(input_size, hidden_size, n_hidden, nn.ReLU)

    def inverse(self, u):
        mu = u * self.mask
        log_s = self.s_net(mu)
        t = self.t_net(mu)
        return mu + (1 - self.mask) * (u * log_s.exp() + t)


class FlowBatchNorm(nn.Module):
    def __init__(self, input_size, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.log_gamma = nn.Parameter(torch.zeros(input_size))
        self.beta = nn.Parameter(torch.zeros(input_size))
        self.register_buffer("running_mean", torch.zeros(input_size))
        self.register_buffer("running_var", torch.ones(input_size))

    def inverse(self, y):
        x_hat = (y - self.beta) * torch.exp(-self.log_gamma)
        return x_hat * torch.sqrt(self.running_var + self.eps) + self.running_mean


class KernelPrior(nn.Module):
    """FKP (RealNVP of masked couplings and batch norms); sample(u [N, k*k]) -> kernels [N, 1, k, k]."""

    def __init__(self, n_blocks=5, input_size=19 ** 2, hidden_size=25, n_hidden=1, kernel_size=19, alpha=1e-6,
                 normalization=1):
        super().__init__()
        self.register_buffer("kernel_size", torch.ones(1) * kernel_size)
        self.register_buffer("alpha", torch.ones(1) * alpha)
        self.register_buffer("normalization", torch.ones(1) * normalization)
        self.register_buffer("base_dist_mean", torch.zeros(input_size))
        self.register_buffer("base_dist_var", torch.ones(input_size))
        self.k = kernel_size
        mods = []
        for i in range(n_blocks):                        # mask 0,1,0,1,... then flipped every block
            mods += [LinearMaskedCoupling(input_size, hidden_size, n_hidden, parity=1 - i % 2), FlowBatchNorm(input_size)]
        self.net = nn.Sequential(*mods)

    def sample(self, u):
        for m in reversed(self.net):
            u = m.inverse(u)
        x = u.view(u.shape[0], 1, self.k, self.k)
        return ((torch.sigmoid(x) - self.alpha) / (1 - 2 * self.alpha)) * self.normalization
