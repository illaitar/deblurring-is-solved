"""The encoder of AdaRevD: UFPNet's encoder half (kernel-code estimator + flow kernel prior, kernel-guided NAFBlocks at
1/1, 1/2, 1/4, 28 NAFBlocks at 1/8, a middle block at 1/16), then the per-level feature scales conv_features.
The full network (net.py) subclasses it, so the weights keep the authors' names (encoder.*, conv_features.*)."""
import torch
import torch.nn as nn

from .blocks.kernel_prior import KernelCode, KernelPrior
from .blocks.nafblock import NAFBlock, NAFBlockKernel


def tlc_window(tlc, train_crop, scale):
    """TLC window at 1 / 2**scale (authors' UFPNetLocal: base 1.5 x the 256 crop); None without TLC."""
    return None if not tlc else (train_crop >> scale) * (3 * train_crop // 2) // train_crop


class UFPNet(nn.Module):
    """forward(x [B, 3, H, W], H and W multiples of 16) -> [e0 (1/1, w), e1 (1/2), e2 (1/4), e3 (1/8), e4 (1/16, 16 w)].
    The kernel code is perturbed by Gaussian noise (torch.randn_like, as the authors' test does: outputs depend on the
    global RNG state; seed it for repeatable outputs)."""

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, kernel_size=19, tlc=False, train_crop=256):
        super().__init__()
        self.kernel_size = kernel_size
        self.kernel_extra = KernelCode(kernel_size)
        self.flow = KernelPrior(n_blocks=5, input_size=kernel_size ** 2, hidden_size=25, n_hidden=1,
                                kernel_size=kernel_size)
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs, self.kernel_down = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c = width
        for i, n in enumerate(enc):
            win = tlc_window(tlc, train_crop, i)
            if n == 1 and i <= 2:
                self.encoders.append(nn.Sequential(NAFBlockKernel(c, win, kernel_size)))
            else:
                self.encoders.append(nn.Sequential(*[NAFBlock(c, win) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            if i < 2:
                self.kernel_down.append(nn.Conv2d(kernel_size ** 2, kernel_size ** 2, 2, 2))
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c, tlc_window(tlc, train_crop, len(enc))) for _ in range(middle)])

    def forward(self, inp):
        b, _, h, w = inp.shape
        k = self.kernel_size
        code, var = self.kernel_extra(inp)
        code = (code - torch.mean(code, dim=[2, 3], keepdim=True)) / torch.std(code, dim=[2, 3], keepdim=True)
        code = code * torch.sqrt(1 - torch.square(var)) + torch.randn_like(code) * var
        kernel = self.flow.sample(code.reshape(code.shape[0] * code.shape[1], -1))
        kernel = kernel.reshape(code.shape[0], code.shape[1], k, k).permute(0, 2, 3, 1).reshape(b, k * k, h, w)
        x = self.intro(inp)
        feats = []
        for i, (enc, down) in enumerate(zip(self.encoders, self.downs)):
            if len(enc) == 1 and i <= 2:
                x = enc[0](x, kernel)
                if i < 2:
                    kernel = self.kernel_down[i](kernel)
            else:
                x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]


class AdaRevDEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> the five scaled encoder features (1/1 ... 1/16) that the decoders take,
    for x padded to a multiple of 16 (replicate) inside."""

    def __init__(self, width=64, tlc=False, **_):
        super().__init__()
        self.encoder = UFPNet(width=width, tlc=tlc)
        chs = [width, width * 2, width * 4, width * 8, width * 16]
        self.conv_features = nn.ParameterList([nn.Parameter(torch.ones((1, c, 1, 1))) for c in chs])
        self.feature_info = [{"num_chs": c, "reduction": 2 ** i, "module": f"conv_features.{i}"}
                             for i, c in enumerate(chs)]
        self.mult = 16

    def encode(self, inp):
        """inp already padded to a multiple of 16."""
        return [s * e for s, e in zip(self.conv_features, self.encoder(inp))]

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.encode(nn.functional.pad(x, (0, -w % 16, 0, -h % 16), mode="replicate"))
