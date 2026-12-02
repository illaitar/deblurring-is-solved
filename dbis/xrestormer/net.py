"""The full network of X-Restormer: XRestormer (the encoder of encoder.py, then the decoder and refinement; restore()
of dbis/restore.py) and fold() (the authors' checkpoint -> the state dict). See dbis/xrestormer/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.transformer import TransformerBlock
from .encoder import XRestormerEncoder, stage


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class XRestormer(Restorer, XRestormerEncoder):
    """Restormer-style U-Net of blocks with channel attention (MDTA) and overlapping cross-attention (OCAB).
    forward(x [B, 3, H, W] in [0, 1]) -> the restored image (pad to 64, crop back). precision: the default of restore(),
    "fp16" (autocast) as the benchmark ran it.
    fast=True (dbisf): the same weights and state dict, run on channels-last token maps with the LayerNorms folded into
    the next 1x1 convs, GDFN's hidden width padded to a multiple of 8, MDTA as one Gram matrix and one product, OCAB's
    windows as views and its relative logits as a gather into scaled_dot_product_attention (blocks/fast.py); restore()
    compiles it by default (torch.compile, mode compile_mode, CUDA graphs with "max-autotune")."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(2, 4, 4, 4), num_refinement_blocks=4,
                 channel_heads=(1, 2, 4, 8), spatial_heads=(1, 2, 4, 8), overlap_ratio=(0.5, 0.5, 0.5, 0.5),
                 window_size=8, spatial_dim_head=16, bias=False, ffn_expansion_factor=2.66, LayerNorm_type="WithBias",
                 pad=64, pad_mode="replicate", precision="fp16", fast=False, compile_mode="max-autotune"):
        super().__init__(inp_channels, dim, num_blocks, channel_heads, spatial_heads, overlap_ratio, window_size,
                         spatial_dim_head, bias, ffn_expansion_factor, LayerNorm_type, pad, pad_mode)

        def st(lvl, n, ch):
            return stage(n, ch, window_size, overlap_ratio[lvl], channel_heads[lvl], spatial_heads[lvl],
                         spatial_dim_head, ffn_expansion_factor, bias, LayerNorm_type)

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = st(2, num_blocks[2], dim * 4)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = st(1, num_blocks[1], dim * 2)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = st(0, num_blocks[0], dim * 2)
        self.refinement = st(0, num_refinement_blocks, dim * 2)
        self.output = nn.Conv2d(dim * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=bias)
        self.precision, self.fast, self.compile_mode = precision, fast, compile_mode
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def forward(self, inp):
        return self._forward_fast(inp) if self.fast else self._forward_plain(inp)

    def _forward_plain(self, inp):
        h, w = inp.shape[-2:]
        x = self.check_image_size(inp)
        e1, e2, e3, lat = self.encode(x)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return (self.output(self.refinement(d1)) + x)[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike."""
        return self._forward_plain(x)

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast matrices of every block from the loaded weights (called after load_state_dict)."""
        for m in self.modules():
            if isinstance(m, TransformerBlock):
                FB.prepare(m)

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
        amp = o["precision"] == "fp16"
        if fwd is None or not getattr(self, "_use_compiled", True):
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=amp):
                return self.forward(t).float()
        # the padding to a multiple of 64 done here, outside the graph: frames of nearly the same size share one graph
        h, w = t.shape[-2:]
        t = self.check_image_size(t)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=amp):
            return fwd(t)[..., :h, :w].float().clone()

    def _forward_fast(self, inp):
        h, w = inp.shape[-2:]
        dev = inp.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        with torch.autocast(dev, enabled=False):
            x = self.check_image_size(inp.float())
            t = FB.conv_nhwc(self.patch_embed.proj, x.to(dt).permute(0, 2, 3, 1).contiguous(), dt)
            e1 = FB.stage_forward(self.encoder_level1, t, dt)
            e2 = FB.stage_forward(self.encoder_level2, FB.down(self.down1_2, e1, dt), dt)
            e3 = FB.stage_forward(self.encoder_level3, FB.down(self.down2_3, e2, dt), dt)
            lat = FB.stage_forward(self.latent, FB.down(self.down3_4, e3, dt), dt)
            d3 = FB.linear_nhwc(self.reduce_chan_level3, torch.cat([FB.up(self.up4_3, lat, dt), e3], -1), dt)
            d3 = FB.stage_forward(self.decoder_level3, d3, dt)
            d2 = FB.linear_nhwc(self.reduce_chan_level2, torch.cat([FB.up(self.up3_2, d3, dt), e2], -1), dt)
            d2 = FB.stage_forward(self.decoder_level2, d2, dt)
            d1 = FB.stage_forward(self.decoder_level1, torch.cat([FB.up(self.up2_1, d2, dt), e1], -1), dt)
            r = FB.stage_forward(self.refinement, d1, dt)
            y = FB.conv_nhwc(self.output, r, dt).permute(0, 3, 1, 2).float() + x
            return y[..., :h, :w].contiguous()


def fold(sd):
    """The authors' state dict (key "params" of Deblurring/net_g_latest.pth) -> the state dict of XRestormer (the same
    names, float32, without a "module." prefix)."""
    if "params" in sd and isinstance(sd["params"], dict):
        sd = sd["params"]
    return {(k[7:] if k.startswith("module.") else k): v.float().contiguous() for k, v in sd.items()}
