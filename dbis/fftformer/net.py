"""The full network of FFTformer: FFTformer (encoder.py, then the FSAS decoder and refinement; restore() of
dbis/restore.py) and fold() (the authors' checkpoint -> our state dict: the same names, so a copy)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks.block import Fuse, TransformerBlock, Upsample
from .encoder import FFTformerEncoder


class FFTformer(Restorer, FFTformerEncoder):
    """FFTformer (Kong et al., CVPR 2023). forward(x [B, 3, H, W] in [0, 1]): replicate-padded to a multiple of 32
    (the benchmark adapter; the authors' test.py pads reflect) and cropped back.
    offset: subtracted from the input and added to the output (0 for the authors' release, 0.5 for the ID-Blau
    retrainings, whose deblur_predict.py feeds RGB/255 - 0.5).
    fast (dbisf): the same weights run in float16 with the Triton kernels of blocks/fast.py (the patch spectra as
    matrix products, folded norms, fused depthwise convs); fast_setup() makes the float16 copies (non-persistent
    buffers, so the state dict is unchanged) and is called by restore() before the first frame."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, dim=48, num_blocks=(6, 6, 12, 8), num_refinement_blocks=4, ffn_expansion_factor=3,
                 bias=False, offset=0.0, fast=False, o_dtype="fp32"):
        super().__init__(dim, num_blocks, ffn_expansion_factor, bias)
        e = ffn_expansion_factor
        self.offset = float(offset)
        self.fast = bool(fast)
        self.o_dtype = o_dtype
        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim * 4, e, bias, att=True) for _ in range(num_blocks[2])])
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)   # unused by the authors too
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim * 2, e, bias, att=True) for _ in range(num_blocks[1])])
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim, e, bias, att=True) for _ in range(num_blocks[0])])
        self.refinement = nn.Sequential(*[TransformerBlock(dim, e, bias, att=True) for _ in range(num_refinement_blocks)])
        self.fuse2 = Fuse(dim * 2)
        self.fuse1 = Fuse(dim)
        self.output = nn.Conv2d(dim, 3, 3, 1, 1, bias=bias)

    def forward(self, x):
        if self.fast:
            return self.fast_forward(x)
        h, w = x.shape[-2:]
        inp = F.pad(x - self.offset, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        e1, e2, e3 = self.encode(inp)
        d = self.fuse2(self.up3_2(self.decoder_level3(e3)), e2)
        d = self.fuse1(self.up2_1(self.decoder_level2(d)), e1)
        d = self.refinement(self.decoder_level1(d))
        return (self.output(d) + inp)[..., :h, :w] + self.offset

    def train_forward(self, x):
        return self(x)

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def fast_setup(self):
        """Float16 copies of the (folded) weights, the DFFN patch matrices and the DFT tables; idempotent."""
        if getattr(self, "_fast_ready", False):
            return
        from .blocks import fast as FB
        for m in self.modules():
            if isinstance(m, TransformerBlock):
                FB.prep_block(m)
            elif isinstance(m, Fuse):
                FB.prep_fuse(m)
        for m in (self.patch_embed.proj, self.down1_2.body[1], self.down2_3.body[1], self.up3_2.body[1],
                  self.up2_1.body[1], self.output):
            FB.prep_conv(m)
        dev = self.output.weight.device
        for i, t in enumerate(FB.dft_tables(dev)):
            self.register_buffer(f"f_tab{i}", t, persistent=False)
        object.__setattr__(self, "_fast_ready", True)

    def fast_forward(self, x):
        from .blocks import fast as FB
        h, w = x.shape[-2:]
        inp = F.pad(x.float() - self.offset, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        tabs = (self.f_tab0, self.f_tab1, self.f_tab2, self.f_tab3)
        od = torch.float16 if self.o_dtype == "fp16" else torch.float32

        def level(seq, t):
            for blk in seq:
                t = FB.block(blk, t, tabs, od)
            return t

        def resample(m, t, s):
            return FB.conv3(m.body[1], F.interpolate(t, scale_factor=s, mode="bilinear", align_corners=False))

        e1 = level(self.encoder_level1, FB.conv3(self.patch_embed.proj, inp.half()))
        e2 = level(self.encoder_level2, resample(self.down1_2, e1, 0.5))
        e3 = level(self.encoder_level3, resample(self.down2_3, e2, 0.5))
        d = FB.fuse(self.fuse2, resample(self.up3_2, level(self.decoder_level3, e3), 2), e2, tabs, od)
        d = FB.fuse(self.fuse1, resample(self.up2_1, level(self.decoder_level2, d), 2), e1, tabs, od)
        d = level(self.refinement, level(self.decoder_level1, d))
        return (FB.conv3(self.output, d).float() + inp)[..., :h, :w] + self.offset

    def _run_images(self, t, o):
        if self.fast:
            self.fast_setup()                          # outside the compiled graph
        return super()._run_images(t, o)

    def _restore_images(self, x, y, o, prep, put):
        """dbisf, whole frames: the 8-bit rounding (the same to_uint8) on the GPU, only the result copied back (the
        base class copies the float32 output to the frames' device first, slow on a busy CPU)."""
        if not self.fast or o["tile"] is not None or y.device == next(self.parameters()).device:
            return super()._restore_images(x, y, o, prep, put)
        from ..restore import to_uint8
        b, t = x.shape[:2]
        flat_x, flat_y = x.reshape(b * t, *x.shape[2:]), y.view(b * t, *y.shape[2:])
        for s in range(0, b * t, o["batch"]):
            out = self._run_images(prep(flat_x[s:s + o["batch"]]), o)
            flat_y[s:s + o["batch"]].copy_(to_uint8(out) if y.dtype == torch.uint8 else out)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1,
                "precision": "fp16" if self.fast else "fp32"}


def fold(sd):
    """The authors' state dict (fftformer_GoPro.pth itself, or key "model_state" of the ID-Blau files) -> ours."""
    return {k[len("module."):] if k.startswith("module.") else k: v.float().contiguous() for k, v in sd.items()}
