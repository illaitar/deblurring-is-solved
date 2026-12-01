"""The encoder of UFPNet: the kernel estimation (code estimator + flow prior -> a 19 x 19 kernel per pixel), the intro
conv, the four encoder stages (kernel attention in the one-block stages) and the middle blocks. The full network
(net.py) subclasses it, so its modules keep the authors' names (kernel_extra, flow, intro, encoders, downs,
kernel_down, middle_blks) in the weights."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.flow import KernelPrior
from .blocks.kernel_code import KernelCode
from .blocks.nafblock import NAFBlock, NAFBlockKernel


def tlc_window(tlc, train_crop, scale):
    """TLC window at 1 / 2**scale: 1.5 x the training crop there (None without TLC), as the authors' dry run sets it."""
    return None if not tlc else (train_crop >> scale) * (3 * train_crop // 2) // train_crop


class UFPNetEncoder(nn.Module):
    """forward(x [B, 3, H, W] in [0, 1]) -> [1/1 (width ch), 1/2, 1/4, 1/8, 1/16 (after the middle blocks)] for the
    input reflect-padded to a multiple of 16 as the network pads it. The kernel estimation draws Gaussian noise
    (the authors' code uncertainty), so outputs depend on the torch RNG state, as the authors' do."""

    def __init__(self, width=64, enc=(1, 1, 1, 28), middle=1, kernel_size=19, tlc=False, train_crop=256, **_):
        super().__init__()
        ks = kernel_size
        self.kernel_size = ks
        self.kernel_extra = KernelCode(ks)
        self.flow = KernelPrior(n_blocks=5, input_size=ks * ks, hidden_size=25, n_hidden=1, kernel_size=ks)
        self.intro = nn.Conv2d(3, width, 3, padding=1)
        self.encoders, self.downs, self.kernel_down = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c, info = width, []
        for s, n in enumerate(enc):
            k = tlc_window(tlc, train_crop, s)
            if n == 1:
                self.encoders.append(nn.Sequential(NAFBlockKernel(c, k, ks)))
            else:
                self.encoders.append(nn.Sequential(*[NAFBlock(c, k) for _ in range(n)]))
            self.downs.append(nn.Conv2d(c, 2 * c, 2, 2))
            self.kernel_down.append(nn.Conv2d(ks * ks, ks * ks, 2, 2))
            info.append({"num_chs": c, "reduction": 2 ** s, "module": f"encoders.{s}"})
            c *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(c, tlc_window(tlc, train_crop, len(enc))) for _ in range(middle)])
        info.append({"num_chs": c, "reduction": 2 ** len(enc), "module": "middle_blks"})
        self.feature_info = info
        self.mult = 2 ** len(enc)

    def pad(self, x):
        h, w = x.shape[-2:]
        return F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="reflect")

    def estimate_kernel(self, inp):
        """inp padded -> (per-pixel kernels [B, ks*ks, H, W], kernels [B, H*W, ks, ks])."""
        b, _, h, w = inp.shape
        ks = self.kernel_size
        with torch.no_grad():
            code, var = self.kernel_extra(inp)
            code = (code - code.mean(dim=[2, 3], keepdim=True)) / code.std(dim=[2, 3], keepdim=True)
            code = code * torch.sqrt(1 - var.square()) + torch.randn_like(code) * var
            k = self.flow.generate(code.reshape(code.shape[0] * code.shape[1], -1))
            k = k.reshape(code.shape[0], code.shape[1], ks, ks)
            return k.permute(0, 2, 3, 1).reshape(b, ks * ks, h, w), k

    def encode(self, inp):
        """inp already padded to a multiple of self.mult."""
        kernel, _ = self.estimate_kernel(inp)
        x = self.intro(inp)
        feats = []
        for enc, down, kdown in zip(self.encoders, self.downs, self.kernel_down):
            if len(enc) == 1:
                x = enc[0](x, kernel)
                kernel = kdown(kernel)
            else:
                x = enc(x)
            feats.append(x)
            x = down(x)
        return feats + [self.middle_blks(x)]

    def forward(self, x):
        return self.encode(self.pad(x))
