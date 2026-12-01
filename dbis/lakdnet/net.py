"""The full network of LaKDNet (encoder.py, then the decoder; restore() of dbis/restore.py) and fold()."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.mixerblock import Mixerblock
from .blocks.resample import Upsample
from .encoder import LaKDNetEncoder, _stage


class LaKDNet(Restorer, LaKDNetEncoder):
    """U-Net of large-kernel Mixerblocks. dim=32: LaKDNet-S (network_s), dim=48: LaKDNet-L (network_l), both with
    blocks 8/12/12/16 and mix kernel 7 (options/Test_configs.yml, Motion). forward(x [B, 3, H, W] in [0, 1]):
    replicate-pad to a multiple of 8 (the benchmark adapter), crop back; the output is clipped to [0, 1] as the
    authors' forward does. Defaults of restore: whole frame, batch 1, fp16 autocast (the benchmark preset).
    fast=True (dbisf): the same weights and state dict, run on channels-last token maps with norm2 folded into the
    FFN's project_in, the FFN hidden width padded to a multiple of 8 and the depthwise convs fused with their GELUs and
    residuals when compiled (blocks/fast.py); restore() compiles it by default (torch.compile, mode "max-autotune")."""
    kind = "image"
    train_checkpoint = ("Mixerblock",)
    precision = "fp16"

    def __init__(self, dim=32, num_blocks=(8, 12, 12, 16), mix_kernel_size=(7, 7, 7, 7), ffn_expansion_factor=2.3,
                 bias=False, LayerNorm_type="WithBias", fast=False, compile_mode="max-autotune"):
        super().__init__(dim, num_blocks, mix_kernel_size, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.fast, self.compile_mode = fast, compile_mode
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = _stage(dim * 4, num_blocks[2], mix_kernel_size[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = _stage(dim * 2, num_blocks[1], mix_kernel_size[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = _stage(dim * 2, num_blocks[0], mix_kernel_size[0], *a)
        self.output = nn.Conv2d(dim * 2, 3, 3, 1, 1, bias=bias)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast tensors of every block and conv from the loaded weights (after load_state_dict)."""
        for m in self.modules():
            if isinstance(m, Mixerblock):
                FB.prepare(m)
        for c in (self.embed, self.down1_2.body[0], self.down2_3.body[0], self.down3_4.body[0], self.up4_3.body[0],
                  self.up3_2.body[0], self.up2_1.body[0], self.reduce_chan_level3, self.reduce_chan_level2, self.output):
            FB.prepare_conv(c)

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))    # this call: the compiled graph or eager
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size (RealBlur has many)
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):       # eager, also after an earlier compiled call
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        # the replicate padding to a multiple of 8 done here (the forward then pads nothing), so that frames of nearly
        # the same size share one compiled graph
        h, w = t.shape[-2:]
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs (mode max-autotune): the output is copied out
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def _forward_fast(self, x):
        h, w = x.shape[-2:]
        dev = x.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        with torch.autocast(dev, enabled=False):
            x = x.float()
            x = F.pad(x, (0, -w % self.mult, 0, -h % self.mult), mode="replicate") if (h % self.mult or w % self.mult) \
                else x
            t = FB.conv_nhwc(self.embed, x.to(dt).permute(0, 2, 3, 1).contiguous(), dt)
            e1 = FB.stage_forward(self.encoder_level1, t, dt)
            e2 = FB.stage_forward(self.encoder_level2, FB.down(self.down1_2, e1, dt), dt)
            e3 = FB.stage_forward(self.encoder_level3, FB.down(self.down2_3, e2, dt), dt)
            lat = FB.stage_forward(self.latent, FB.down(self.down3_4, e3, dt), dt)
            d3 = FB.stage_forward(self.decoder_level3, FB.reduce_cat(self.reduce_chan_level3,
                                                                     FB.up(self.up4_3, lat, dt), e3, dt), dt)
            d2 = FB.stage_forward(self.decoder_level2, FB.reduce_cat(self.reduce_chan_level2,
                                                                     FB.up(self.up3_2, d3, dt), e2, dt), dt)
            d1 = FB.stage_forward(self.decoder_level1, torch.cat([FB.up(self.up2_1, d2, dt), e1], -1), dt)
            y = FB.conv_nhwc(self.output, d1, dt).permute(0, 3, 1, 2).float() + x
            return torch.clip(y, 0, 1)[..., :h, :w].contiguous()

    def forward(self, x):
        return self._forward_fast(x) if self.fast else self._forward_plain(x)

    def _forward_plain(self, x):
        h, w = x.shape[-2:]
        inp = self._padin(x, self.mult)
        e1, e2, e3, lat = self.encode(inp)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return torch.clip(self.output(d1) + inp, 0, 1)[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike: the fast tensors are derived from
        the weights and do not carry gradients."""
        return self._forward_plain(x)


def fold(sd):
    """The authors' checkpoint (a plain state dict, train_on_{gopro,realj,realr}_{s,l}.pth) -> our state dict:
    the same names, float32, without a "module." prefix."""
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
