"""The full network of LoFormer (LoFormerEncoder, then the decoder; restore() of dbis/restore.py) and fold() (the
authors' checkpoint -> our state dict, a plain copy: the names are the authors'). See dbis/loformer/__init__.py.

fast=True (dbisf-LoFormer-L): the same weights and state dict, run by blocks/fast.py (channels-last token maps, folded
LayerNorms, the DCT in float32 by the real FFT or float32 products, float16 convs and attention, compiled)."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks import fast as FS
from .blocks.block import LoBlock
from .blocks.resize import Upsample
from .encoder import LoFormerEncoder


class LoFormer(Restorer, LoFormerEncoder):
    """U-Net of LoBlocks. Defaults: LoFormer-L of the release (dim 48, enc 1, 2, 6, middle 9, dec 6, 2, 2).
    forward(x [B, 3, H, W] in [0, 1]) -> [B, 3, H, W]: replicate-padded to a multiple of 8 (as the benchmark adapter),
    the whole frame at once (the adapter sets train_size=None; the authors' own test splits 384 windows).
    restore() defaults: whole frame, one frame per call, float32.
    ln_eps: the LayerNorm epsilon, 1e-5 (the authors' release) or 1e-6 (the UniMotionDeblur release, whose
    LoFormer_arch.py in the DeepRFTv3 fork defines its own LayerNorm).
    train_size, overlap: None = the whole frame. An int = the authors' in-model grid (LoFormer.grids /
    grids_inverse): the padded frame is cut into train_size x train_size windows (a side shorter than train_size
    keeps its length) that overlap by `overlap` px, the last window moved back to end at the border; all windows
    run as one batch, their outputs (before the input residual) are blended with the authors' linear ramps and
    summed, then the input is added. dbis-LoFormer-Ltiled-UniMotionDeblur: 384 / 32 (test_LoformerLarge.yml).
    fast (dbisf): fast_dtype is the compute dtype of the convs and the attention ("fp16", "bf16" or "fp32"), fast_dct
    how the float32 DCT is made ("fft2", "fft", "mm32" or "tf32"); the fast forward ignores autocast (its precision is its
    own), and restore() compiles it by default. fast needs ln_eps 1e-5 and train_size None."""
    kind = "image"
    train_checkpoint = ("LoBlock",)

    def __init__(self, dim=48, enc_blk_nums=(1, 2, 6), middle_blk_num=9, dec_blk_nums=(6, 2, 2), heads_enc=(1, 2, 4),
                 heads_mid=8, window_size=8, ffn_expansion_factor=2.66, bias=True, fast=False, fast_dtype="fp16",
                 fast_dct="fft2", fast_compile="max-autotune", fast_unit="whole", ln_eps=1e-5, train_size=None,
                 overlap=32):
        super().__init__(dim, enc_blk_nums, middle_blk_num, heads_enc, heads_mid, window_size, ffn_expansion_factor,
                         bias, ln_eps)
        if fast and (ln_eps != 1e-5 or train_size):
            raise ValueError("fast (dbisf) implements ln_eps 1e-5 and the whole frame (train_size None) only")
        if train_size and not 0 < overlap < train_size:
            raise ValueError(f"overlap {overlap}: more than 0 and less than train_size {train_size}")
        heads_dec = tuple(heads_enc)[::-1]
        self.ups, self.reduce_chan, self.decoders = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        chan = dim * 2 ** len(enc_blk_nums)
        for j, n in enumerate(dec_blk_nums):
            self.ups.append(Upsample(chan))
            if j < len(dec_blk_nums) - 1:
                self.reduce_chan.append(nn.Conv2d(chan, chan // 2, kernel_size=1, bias=bias))
                chan //= 2
            else:
                self.reduce_chan.append(nn.Identity())
            self.decoders.append(nn.Sequential(*[LoBlock(chan, heads_dec[j], ffn_expansion_factor, bias, window_size,
                                                         ln_eps) for _ in range(n)]))
        self.output = nn.Conv2d(dim * 2, 3, kernel_size=3, stride=1, padding=1, bias=bias)
        self.fast, self.fast_dtype, self.fast_dct, self.fast_compile = fast, fast_dtype, fast_dct, fast_compile
        self.fast_unit = fast_unit
        self.ln_eps, self.train_size, self.overlap = ln_eps, train_size, overlap
        self._fast_ready = False

    def _defaults(self):
        """dbisf: precision "fp16" (the fast forward keeps its own mixed precision, float32 DCT and residual stream,
        float16 products and attention, whatever autocast says); restore(..., compile=True or a mode) compiles it."""
        d = super()._defaults()
        if self.fast:
            d["precision"] = "fp16"
        return d

    def prepare(self):
        """dbisf: derive the fast tensors (non-persistent buffers) from the loaded weights; called once after loading
        (and by the first fast forward if it was not)."""
        FS.prepare(self, FS.DTYPES[self.fast_dtype])
        self._fast_ready = True
        return self

    def forward(self, inp):
        h, w = inp.shape[-2:]
        xp = self.pad(inp)
        if self.fast:
            if not self._fast_ready:
                self.prepare()
            if not torch.compiler.is_compiling():
                self.warm(*xp.shape[-2:])
            f = self.__dict__.get("_fast_compiled") or self._fast_forward
            return f(xp)[..., :h, :w]
        if self.train_size:
            return torch.cat([self._grid_forward(xp[i:i + 1]) for i in range(xp.shape[0])])[..., :h, :w]
        return (self._body(xp) + xp)[..., :h, :w]

    def _body(self, x):
        """The network without the input residual, on maps already padded."""
        *skips, x = self.encode(x)
        for up, red, dec, skip in zip(self.ups, self.reduce_chan, self.decoders, reversed(skips)):
            x = dec(red(torch.cat([up(x), skip], dim=1)))
        return self.output(x)

    def _grid_forward(self, x):
        """One padded frame [1, 3, H, W] through the authors' grids (train_size windows, overlap), as their
        LoFormer.grids / get_overlap_matrix / grids_inverse: the same windows, ramps, products and sums in the same
        order (ek1 / ek2: the overlap of the last window, blended with ramps of that length)."""
        _, c, H, W = x.shape
        k1, k2 = min(H, self.train_size), min(W, self.train_size)
        o1 = o2 = self.overlap
        s1, s2 = k1 - o1, k2 - o2
        nr, nc = (H - o1 - 1) // s1 + 1, (W - o2 - 1) // s2 + 1
        step_i, step_j = (k1 if nr == 1 else s1), (k2 if nc == 1 else s2)
        boxes, i, last_i = [], 0, False
        while i < H and not last_i:
            j, last_j = 0, False
            if i + k1 >= H:
                i, last_i = H - k1, True
            while j < W and not last_j:
                if j + k2 >= W:
                    j, last_j = W - k2, True
                boxes.append((i, j))
                j += step_j
            i += step_i
        outs = self._body(torch.cat([x[:, :, a:a + k1, b:b + k2] for a, b in boxes], dim=0))
        dev = outs.device
        ek1, ek2 = nr * s1 + o1 * 2 - H, nc * s2 + o2 * 2 - W
        w1 = torch.linspace(1., 0., o2).view(1, 1, o2).to(dev)
        w2 = torch.linspace(0., 1., o2).view(1, 1, o2).to(dev)
        h1 = torch.linspace(1., 0., o1).view(1, o1, 1).to(dev)
        h2 = torch.linspace(0., 1., o1).view(1, o1, 1).to(dev)
        ew1 = torch.linspace(1., 0., ek2).view(1, 1, ek2).to(dev)
        ew2 = torch.linspace(0., 1., ek2).view(1, 1, ek2).to(dev)
        eh1 = torch.linspace(1., 0., ek1).view(1, ek1, 1).to(dev)
        eh2 = torch.linspace(0., 1., ek1).view(1, ek1, 1).to(dev)
        preds = torch.zeros((1, c, H, W), device=dev)
        for n, (i, j) in enumerate(boxes):
            if i != 0 and i + k1 != H:
                outs[n, :, :o1, :] *= h2
            if i + k1 * 2 - ek1 < H:
                outs[n, :, -o1:, :] *= h1
            if i + k1 == H:
                outs[n, :, :ek1, :] *= eh2
            if i + k1 * 2 - ek1 == H:
                outs[n, :, -ek1:, :] *= eh1
            if j != 0 and j + k2 != W:
                outs[n, :, :, :o2] *= w2
            if j + k2 * 2 - ek2 < W:
                outs[n, :, :, -o2:] *= w1
            if j + k2 == W:
                outs[n, :, :, :ek2] *= ew2
            if j + k2 * 2 - ek2 == W:
                outs[n, :, :, -ek2:] *= ew1
            preds[0, :, i:i + k1, j:j + k2] += outs[n]
        return preds + x

    def warm(self, h, w):
        """dbisf: makes the DCT tables for h x w frames eagerly (forward does it before its compiled call; call it
        yourself before torch.compile(net.forward) with CUDA graphs, e.g. net.warm(720, 1280))."""
        hp, wp = -(-h // 8) * 8, -(-w // 8) * 8
        FS.warm(hp, wp, next(self.parameters()).device, self.fast_dct, len(self.encoders) + 1)
        return self

    def _fast_forward(self, xp):
        """dbisf on the padded frame: its own precision, whatever autocast says."""
        with torch.autocast("cuda", enabled=False):
            return FS.forward(self, xp.float(), FS.DTYPES[self.fast_dtype], self.fast_dct,
                              self.__dict__.get("_tb_fn") or FS.tb_core)

    def _compile(self, mode):
        """dbisf: fast_unit "whole" compiles the whole fast forward of the padded frame (one graph per padded size,
        the fastest); "block" compiles each TransformerBlock (FS.tb_core: one graph per map size and width, shared by
        the blocks of a stage, so a new frame size compiles in minutes) and leaves the convs between the stages eager.
        dbis: the whole forward."""
        if not self.fast:
            return super()._compile(mode)
        if not self._fast_ready:
            self.prepare()
        if self.fast_unit == "whole":
            if self.__dict__.get("_fast_compiled") is None:
                object.__setattr__(self, "_fast_compiled", torch.compile(self._fast_forward, mode=mode, dynamic=False))
        elif self.__dict__.get("_tb_fn") is None:
            self.set_block_fn(torch.compile(FS.tb_core, mode=mode, dynamic=False))

    def set_block_fn(self, fn):
        """dbisf: the function that runs one TransformerBlock (FS.tb_core, or a compiled version of it)."""
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 4096)
        object.__setattr__(self, "_tb_fn", fn)

    def train_forward(self, x):
        return self(x)


def fold(sd):
    """The authors' state dict (key "params" of net_g_*.pth; key "params_ema" of the UniMotionDeblur
    ckpts/LoFormer/uniMotionDeblur.pth) -> ours: the same names and tensors."""
    return {k[7:] if k.startswith("module.") else k: v.float().contiguous() for k, v in sd.items()}
