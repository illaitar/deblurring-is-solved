"""The full network of DeepRFT (v1, MIMO-UNet with Res FFT-Conv blocks), fold() (the authors' training checkpoint
-> our state dict) and fold_fast() (our state dict -> the one of fast=True, dbisf). See dbis/deeprft/__init__.py."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.conv import BasicConv
from .blocks.fast import FastAFF, FastResFFTBlock, FastStage
from .blocks.fusion import AFF
from .blocks.resfft import Stage
from .blocks.windows import partition, reverse
from .encoder import DeepRFTEncoder


class DeepRFT(Restorer, DeepRFTEncoder):
    """num_res 4 (DeepRFT-S), 8 (DeepRFT), 20 (DeepRFT+). win: None = whole frame (replicate-padded to a multiple of 4,
    as the benchmark adapter does), 256 = the authors' test.py --win_size 256 windows (all windows in one batch).
    forward(x [B, 3, H, W] in [0, 1]) -> the final full-scale output (inference=True of the authors).
    fast=True (dbisf): float16 convs, orthonormal float32 FFTs with the spectral 1x1 convs as matmuls, AFF's 1x1 conv
    at the scale of each input, no side outputs (blocks/fast.py); weights from fold_fast(), and fast_setup() (float16
    weights) before timing or compiling (restore(compile=...) calls it).
    mult: the replicate padding multiple of the whole frame (4; 8 for dbis-DeepRFT-UniMotionDeblur, as its benchmark
    adapter pads). The DeepRFTv3 fork's checkpoint (plain bias-free convs) is the same network: fold() renames it."""
    kind = "image"
    train_checkpoint = ("ResFFTBlock",)
    fast_fp16 = True             # dbisf: False runs the fast graph in float32 (to check its algebra against dbis)

    def __init__(self, num_res=8, win=None, base=32, fast=False, mult=4):
        super().__init__(num_res, base, fast, mult)
        c = base
        self.win, self.fast = win, fast
        S = FastStage if fast else Stage
        self.Decoder = nn.ModuleList([S(4 * c, num_res), S(2 * c, num_res), S(c, num_res)])
        self.Convs = nn.ModuleList([BasicConv(4 * c, 2 * c, 1), BasicConv(2 * c, c, 1)])
        if fast:
            self.AFFs = nn.ModuleList([FastAFF(c, c, 0), FastAFF(c, 2 * c, 1)])
            if win:              # 256 / 128 / 64 px transforms: the CPU-consistent inverse (FastResFFTBlock.cpu_c2r)
                for m in self.modules():
                    if isinstance(m, FastResFFTBlock):
                        m.cpu_c2r = True
        else:
            self.ConvsOut = nn.ModuleList([BasicConv(4 * c, 3, 3, relu=False), BasicConv(2 * c, 3, 3, relu=False)])
            self.AFFs = nn.ModuleList([AFF(7 * c, c), AFF(7 * c, 2 * c)])

    def _defaults(self):
        return dict(super()._defaults(), precision="fp16" if self.fast else "fp32")

    def _restore_images(self, x, y, o, prep, put):
        """dbisf: as Restorer's, but each output is converted (to uint8 with out="uint8") on the GPU before it is
        copied to the device of the frames; the base class converts on the CPU, which costs more than the network for
        the smaller dbisf models. The same values."""
        if not self.fast or o["tile"] is not None:
            return super()._restore_images(x, y, o, prep, put)
        b, t = x.shape[:2]
        flat_x, flat_y = x.reshape(b * t, *x.shape[2:]), y.view(b * t, *y.shape[2:])
        for s in range(0, b * t, o["batch"]):
            put(flat_y[s:s + o["batch"]], self._run_images(prep(flat_x[s:s + o["batch"]]), o))

    def run(self, x):
        """The network on x with H, W multiples of 4."""
        if self.fast:
            return self.run_fast(x)
        res1, res2, z = self.encode(x)
        z12 = F.interpolate(res1, scale_factor=0.5)
        z21 = F.interpolate(res2, scale_factor=2)
        z42 = F.interpolate(z, scale_factor=2)
        z41 = F.interpolate(z42, scale_factor=2)
        res2 = self.AFFs[1](z12, res2, z42)
        res1 = self.AFFs[0](res1, z21, z41)
        z = self.feat_extract[3](self.Decoder[0](z))       # ConvsOut (side outputs) are unused at inference
        z = self.Decoder[1](self.Convs[0](torch.cat([z, res2], 1)))
        z = self.feat_extract[4](z)
        z = self.Decoder[2](self.Convs[1](torch.cat([z, res1], 1)))
        return self.feat_extract[5](z) + x

    def run_fast(self, x):
        """dbisf: x float32 [B, 3, H, W], H and W multiples of 4 -> float32. Float16 throughout (float16 weights after
        fast_setup(); with float32 weights under float16 autocast), the FFTs in float32, the final residual on the
        float32 input. With float16 weights an outer autocast is switched off: it would run the nearest-neighbour
        resampling in float32."""
        x = x.float().contiguous()
        half = self.fast_fp16
        w16 = self.feat_extract[0].main[0].W.dtype == torch.float16
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=half and not w16):
            res1, res2, z = self.encode(x.half() if half else x)
            r2 = self.AFFs[1](res1, res2, z)
            r1 = self.AFFs[0](res1, res2, z)
            z = self.feat_extract[3](self.Decoder[0](z))
            z = self.Decoder[1](self.Convs[0](torch.cat([z, r2], 1)))
            z = self.feat_extract[4](z)
            z = self.Decoder[2](self.Convs[1](torch.cat([z, r1], 1)))
            y = self.feat_extract[5](z)
        return y.float() + x

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.win:
            xw, sizes = partition(x, self.win)
            return reverse(self.run(xw), self.win, h, w, sizes)
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        return self.run(xp)[..., :h, :w]

    def train_forward(self, x):
        return self.run(x)

    @torch.no_grad()
    def fast_setup(self):
        """dbisf: weights in float16 (idempotent), and inductor's layout optimisation off for this process: it would
        hand the FFTs channels_last maps, on which cuFFT is 3 to 4 times slower (the whole network stays NCHW)."""
        if self.fast:
            self.half()
            import torch._inductor.config as ic
            ic.layout_optimization = False
        return self

    def _compile(self, mode):
        self.fast_setup()
        super()._compile(mode)


_PLAIN = (("main.conv1.weight", "main.0.main.0.W"), ("main.conv2.weight", "main.1.main.0.W"),
          ("main_fft.complex_weight1_linear.weight", "main_fft.0.main.0.W"),
          ("main_fft.complex_weight2_linear.weight", "main_fft.1.main.0.W"))


def fold_plain(sd):
    """The DeepRFTv3 fork's DeepRFT (UniMotionDeblur checkpoint, key "params_ema"): plain bias-free convs, no DO-Conv,
    so only names change: conv_bench main.conv1 / main.conv2 and fft_branch complex_weight{1,2}_linear become our
    main.{0,1}.main.0.W / main_fft.{0,1}.main.0.W, every other main.0.weight becomes main.0.W except the transposed
    convs (feat_extract 3 and 4), which keep weight."""
    out = {}
    for k, v in sd.items():
        k = k.removeprefix("module.")
        for a, b in _PLAIN:
            if k.endswith(a):
                k = k[:-len(a)] + b
                break
        else:
            if k.endswith("main.0.weight") and not k.startswith(("feat_extract.3.", "feat_extract.4.")):
                k = k[:-len("weight")] + "W"
        out[k] = v.float().contiguous()
    return out


def fold(sd):
    """The authors' checkpoint (key "state_dict", training-time DO-Conv W, D, D_diag) -> our state dict: the authors'
    utils.load_checkpoint_compress_doconv, W' = einsum('ims,ois->oim', D + D_diag, W) reshaped to [o, i, k, k].
    A checkpoint without DO-Conv tensors (the DeepRFTv3 fork's, UniMotionDeblur) goes through fold_plain()."""
    if not any(k.endswith(".W") for k in sd):
        return fold_plain(sd)
    out = {}
    for k, v in sd.items():
        if k.endswith("W") and k[:-1] + "D" in sd:
            D = sd[k[:-1] + "D"] + sd[k[:-1] + "D_diag"]
            o, i, mn = v.shape
            m = math.isqrt(mn)
            out[k] = torch.einsum("ims,ois->oim", D, v).reshape(o, i, m, m)
        elif k.endswith("D") or k.endswith("D_diag"):
            continue
        elif k.endswith("W"):
            o, i, mn = v.shape
            m = math.isqrt(mn)
            out[k] = v.reshape(o, i, m, m)
        else:
            out[k] = v
    return {k.removeprefix("module."): v.float().contiguous() for k, v in out.items()}


def fold_fast(sd, base=32):
    """Our state dict (fold()) -> the state dict of DeepRFT(fast=True), exact (reshapes and splits only): the spectral
    1x1 kernels of every block as [out, in] matrices, AFF's first 1x1 kernel split by input (c, 2c, 4c), the unused
    side outputs (ConvsOut) dropped."""
    c = base
    out = {}
    for k, v in sd.items():
        if k.startswith("ConvsOut."):
            continue
        if ".main_fft." in k:
            p, rest = k.split(".main_fft.")
            name = {"0.main.0.W": ".fft1", "1.main.0.W": ".fft2"}[rest]
            out[p + name] = v[:, :, 0, 0].contiguous()
            continue
        if k.startswith("AFFs."):
            j, rest = k[len("AFFs."):].split(".", 1)
            if rest == "conv.0.main.0.W":
                out[f"AFFs.{j}.w1a"] = v[:, :c].contiguous()
                out[f"AFFs.{j}.w1b"] = v[:, c:3 * c].contiguous()
                out[f"AFFs.{j}.w1c"] = v[:, 3 * c:].contiguous()
            elif rest == "conv.1.main.0.W":
                out[f"AFFs.{j}.conv2.main.0.W"] = v
            else:
                raise KeyError(k)
            continue
        out[k] = v
    return out
