"""The full network of UniDeblur (DeepRFTv3): the encoder of encoder.py, the kernel branches, the decoder and the output
conv; restore() of dbis/restore.py. fold() turns the authors' checkpoint into its state dict. See
dbis/unideblur/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.gateblock import ResGateBlock
from .blocks.grids import grids, grids_inverse
from .blocks.norm import LayerNorm
from .blocks.resize import Upsample
from .blocks.ss2d import ResSS2D
from .encoder import UniDeblurEncoder, level

# kernel branch per level (0 = 1/1, 1 = 1/2, 2 = 1/4, the authors' indexing of kernel_learning): name suffix of its
# modules, patch size, overlap, channels of the spectral blocks (k_channels); the same in every training log
KER = {0: ("_max", 256, 32, 48), 1: ("_mid", 128, 16, 96), 2: ("", 64, 8, 192)}


def _seq(*mods):
    seq = nn.Sequential()
    for i, m in enumerate(mods):
        seq.add_module(f"block{i}", m)
    return seq


class UniDeblur(Restorer, UniDeblurEncoder):
    """Three-level U-Net (dim 48) with learned spectral filters ("kernel learning") on overlapping patches.
    size "B": BioBlocks (1, 4, 12), ResGateBlocks in the kernel branch; "L": EVSBlocks (6, 6, 12; whole-map state
    space scans), ResSS2D in the kernel branch. kernel_learning (1/1, 1/2, 1/4) as the authors' list: (False, False,
    True) = k3 (only at 1/4, after encoder_level3), (True, True, True) = k123 (also after the skip additions at 1/2 and
    1/1). A kernel branch cuts its map into overlapping 64 / 128 / 256 px patches (1/4, 1/2, 1/1), takes their rfft2,
    maps [real, imag] through LayerNorm and 4 blocks to a transfer function, multiplies, irfft2, blends the patches
    back (blocks/grids.py) and fuses them with the map by a 1x1 conv.
    forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W], not clamped; replicate-padded to a multiple of 8 and cropped back,
    as the benchmark adapter (the authors' test reflect-pads to 8). Defaults of restore: whole frame, batch 1, fp32
    (the benchmark preset; the authors' test has use_amp False)."""
    kind = "image"
    train_checkpoint = ("BioBlock", "EVSBlock", "ResSS2D")

    def __init__(self, size="B", kernel_learning=(False, False, True), dim=48, precision="fp32"):
        super().__init__(size, dim)
        self.kernel_learning = tuple(bool(k) for k in kernel_learning)
        self.precision = precision
        nb = self.num_blocks
        chans = (dim, dim * 2, dim * 4)
        for lv in (2, 1, 0):
            if not self.kernel_learning[lv]:
                continue
            sfx, _, _, k = KER[lv]
            c = chans[lv]
            blk = (lambda: ResGateBlock(k)) if size == "B" else (lambda: ResSS2D(k))
            setattr(self, "kernel_ins" + sfx, nn.Sequential(nn.Conv2d(c * 2, k, 1, bias=False)))
            setattr(self, "kernel_first_blks" + sfx, _seq(LayerNorm(k, eps=1e-6)))
            setattr(self, "kernel_blks" + sfx, _seq(*[blk() for _ in range(4)]))
            setattr(self, "kernel_end_blks" + sfx, _seq(nn.Identity()))
            setattr(self, "kernel_outs" + sfx, nn.Sequential(nn.Conv2d(k, c * 2, 1, bias=False)))
            setattr(self, "proj_feature_outs" + sfx, nn.Sequential(nn.Conv2d(c * 2, c, 1, bias=False)))
        self.decoder_level3 = level(size, dim * 4, nb[2])
        self.up3_2 = Upsample(dim * 4)
        self.decoder_level2 = level(size, dim * 2, nb[1])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = level(size, dim, nb[0])
        self.output = nn.Conv2d(dim, 3, 3, padding=1, bias=False)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def kernel_branch(self, x, lv):
        """The authors' kernel learning at level lv (eval path: overlapping patches), fused with x."""
        sfx, ker, ov, _ = KER[lv]
        x_0, layout = grids(x, (ker, ker), (ov, ov))
        x_fft = torch.fft.rfft2(x_0)
        x_ = torch.cat([x_fft.real, x_fft.imag], dim=1)
        for name in ("kernel_ins", "kernel_first_blks", "kernel_blks", "kernel_end_blks", "kernel_outs"):
            x_ = getattr(self, name + sfx)(x_)
        x_real, x_imag = torch.chunk(x_, 2, dim=1)
        x_1 = torch.fft.irfft2(torch.complex(x_real, x_imag) * x_fft)
        x_1 = grids_inverse(x_1, layout)
        return getattr(self, "proj_feature_outs" + sfx)(torch.cat([x, x_1], dim=1))

    def forward(self, inp):
        h, w = inp.shape[-2:]
        inp = self.pad(inp, self.mult)
        kl = self.kernel_learning
        e1, e2, e3 = self.encode(inp)
        if kl[2]:
            e3 = self.kernel_branch(e3, 2)
        x = self.up3_2(self.decoder_level3(e3)) + e2
        if kl[1]:
            x = self.kernel_branch(x, 1)
        x = self.up2_1(self.decoder_level2(x)) + e1
        if kl[0]:
            x = self.kernel_branch(x, 0)
        x = self.output(self.decoder_level1(x)) + inp
        return x[..., :h, :w]

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' checkpoint (key "params_ema", or the whole file) -> the state dict of UniDeblur: the same names,
    float32, without the three side heads up_decs, up_decs_mid, up_decs_max (MultiScale supervision of the kernel
    branches: the authors run them only in training, they never touch the output)."""
    if "params_ema" in sd:
        sd = sd["params_ema"]
    return {k: v.float().contiguous() for k, v in sd.items() if not k.startswith("up_decs")}
