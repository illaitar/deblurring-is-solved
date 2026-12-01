"""The full network of SIUN: SIUN (the scale step of src/model/model.py DDModel.build_generator, iterated over a Gaussian
pyramid as src/application.py does; restore() of dbis/restore.py) and fold() (the authors' Keras weights -> the state
dict of SIUN). See dbis/siun/__init__.py."""
import torch
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.resblock import RDB, run_res
from .blocks.tfops import depth_to_space, gauss_reduce
from .encoder import SIUNEncoder


class SIUN(Restorer, SIUNEncoder):
    """One scale step: (blurred image at h x w, previous estimate) -> U-Net -> 3 RDBs -> global fusion -> x2
    depth-to-space -> coarse estimate at 2h x 2w -> second U-Net with the blurred image at 2h x 2w -> estimate.
    forward(x) takes [B, 3, H, W] in [0, 1], replicate-pads to a multiple of 64 (the benchmark adapter; the authors'
    application reflect-pads to 256), builds the Gaussian pyramid of `iters` levels (application default 4), starts
    from the coarsest blurred level as the estimate and runs the step `iters` times, then crops back.

    fast=True (dbisf): the same weights and state dict, run through blocks/fast.py (weights kept in float16 and float32
    channels-last copies made once after load_state_dict, 'same' padding inside the convs, the transposed convs
    without their cropped border); restore() compiles it by default (torch.compile, mode `compile_mode`, with CUDA
    graphs)."""
    kind = "image"
    train_checkpoint = ("ResBlock", "RDB")

    def __init__(self, iters=4, mult=64, fast=False, compile_mode="max-autotune", fast_cfg=None):
        super().__init__()                                    # conv2d_1 .. conv2d_22 (encoder.py)
        self.iters, self.mult = iters, mult
        self.fast, self.compile_mode = fast, compile_mode
        self.fast_cfg = dict(FB.DEFAULT_CFG, **(fast_cfg or {}))
        self._unet_dec(self.unet1, out_block=False)           # conv2d_23 .. 34, conv2d_transpose_1, 2
        rdb = []
        for _ in range(3):
            dense = [self._conv(32 + i * 32, 32, 3, bias=False) for i in range(6)]
            rdb.append(RDB(dense, self._conv(32 + 6 * 32, 32, 1, bias=False)))
        object.__setattr__(self, "rdb", rdb)
        object.__setattr__(self, "fdlf", self._conv(96, 32, 1))
        object.__setattr__(self, "fgf", self._conv(32, 32, 3))
        object.__setattr__(self, "us", self._conv(32, 128, 3))
        object.__setattr__(self, "d3", self._conv(32, 3, 3))
        self.unet2 = self._unet_dec(self._unet_enc(6), out_block=True)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    # ---------------------------------------------------------------- dbisf
    def prepare(self):
        """dbisf: the float16 / float32 channels-last weight copies (called after load_state_dict)."""
        FB.prepare(self)

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        if not self.fast:
            return super()._run_images(t, o)
        fwd = getattr(self, "_compiled", None)
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            if fwd is None or not getattr(self, "_use_compiled", True):
                return self.forward(t).float()
            torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs: the output is copied out of the pool
            return fwd(t).float().clone()

    # ---------------------------------------------------------------- the network
    def step(self, small, up):
        """small [B, 6, h, w] = (blurred image at h x w, previous estimate); up [B, 3, 2h, 2w] the blurred image."""
        f_ = self.conv1(small)
        f = self._dec(self.unet1, self._enc(self.unet1, f_))
        feats = []
        for blk in self.rdb:
            f = blk(f)
            feats.append(f)
        fdf = self.fgf(self.fdlf(torch.cat(feats, 1))) + f_
        d3 = torch.tanh(self.d3(depth_to_space(self.us(fdf)))) / 2 + 0.5
        return self._dec(self.unet2, self._enc(self.unet2, torch.cat([up, d3], 1)))

    def forward(self, x):
        if self.fast:
            return FB.forward(self, x)
        h, w = x.shape[-2:]
        xp = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        pyr = [xp]
        for _ in range(self.iters):
            pyr.append(gauss_reduce(pyr[-1]))
        gen = pyr[self.iters]
        for i in range(self.iters, 0, -1):
            gen = self.step(torch.cat([pyr[i], gen], 1), pyr[i - 1])
        return gen[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py) runs the plain graph for dbis and dbisf alike."""
        fast = self.fast
        self.fast = False
        try:
            return self(x)
        finally:
            self.fast = fast

    def _defaults(self):
        # the benchmark rows: whole frame, batch 1, fp16 autocast (fastbl's 20-frame fp16 check passed, -0.0012 dB)
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}


def read_h5(path):
    """The authors' generator.h5 (Keras) -> {"conv2d_N/kernel:0": array, ...}. Needs h5py (only here)."""
    import h5py
    import numpy as np
    out = {}
    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        for ln in g.attrs["layer_names"]:
            ln = ln.decode() if isinstance(ln, bytes) else ln
            for n in g[ln].attrs["weight_names"]:
                n = n.decode() if isinstance(n, bytes) else n
                out[n] = torch.from_numpy(np.asarray(g[ln][n]))
    return out


def fold(sd):
    """The Keras weights ({"conv2d_N/kernel:0": HWIO, ".../bias:0"}, from read_h5) -> the state dict of SIUN:
    kernels transposed to OIHW (Conv2DTranspose kernels are H W out in, which is the in out H W of PyTorch after the
    same transpose). Every Keras tensor is used."""
    out, used = {}, set()
    for k, v in sd.items():
        name, t = k.split("/")
        v = torch.as_tensor(v).float()
        pre = "deconvs." if name.startswith("conv2d_transpose") else "convs."
        if t == "kernel:0":
            out[pre + name + ".weight"] = v.permute(3, 2, 0, 1).contiguous()
        elif t == "bias:0":
            out[pre + name + ".bias"] = v.contiguous()
        else:
            raise KeyError(k)
        used.add(k)
    assert used == set(sd)
    return out
