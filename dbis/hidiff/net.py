"""The full network of HI-Diff: HIDiff (the encoder of encoder.py, then the decoder; restore() of dbis/restore.py) and
fold() (the authors' three checkpoints net_g, net_le_dm, net_d -> the state dict of HIDiff). See dbis/hidiff/__init__.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.transformer import HIM, BasicLayer, TransformerBlock, Upsample
from .encoder import HIDiffEncoder


class HIDiff(Restorer, HIDiffEncoder):
    """HI-Diff stage-2 inference (HI_Diff_S2.test). Defaults: the GoPro release (options/test/GoPro.yml: ffn 2.66,
    latent_encoder_gelu with 6 blocks, `denoising` eps predictor, 8 steps of the local sampler). The RealBlur releases:
    ffn_expansion_factor=2, ldm=True, le_blocks=5, timesteps=16 (simple_denoise, ldm/ddpm.py x0 sampler).
    forward(x [, noise]) takes [B, 3, H, W] in [0, 1], any H, W (replicate-padded to a multiple of 8 and cropped back,
    as the benchmark adapter does; the authors reflect-pad, the same on 1280x720). The prior starts from N(0, I) drawn
    from a generator seeded `seed` (100, the test yml's manual_seed) per frame, so the output is deterministic and
    equals the leaderboard run. restore() defaults: whole frame, one frame per call, fp16 autocast (the leaderboard run).
    fast=True (dbisf): the same weights and state dict; the prior's start noise drawn once (the same seeded draw) and
    kept as a buffer, the U-Net run on channels-last token maps with folded LayerNorms, MDTA as one Gram matrix and one
    product per block, HIM as two thin products per pixel (blocks/fast.py); restore() compiles it by default
    (torch.compile, mode "max-autotune", CUDA graphs)."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(3, 5, 6, 6), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias", embed_dim=64,
                 group=4, ldm=False, le_blocks=6, d_inner=512, d_blocks=4, n_denoise_res=4, timesteps=8,
                 linear_start=0.1, linear_end=0.99, seed=100, precision="fp16", fast=False,
                 compile_mode="max-autotune"):
        super().__init__(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type, embed_dim,
                         group, ldm, le_blocks, d_inner, d_blocks, n_denoise_res, timesteps, linear_start, linear_end,
                         seed)
        self.precision, self.fast, self.compile_mode = precision, fast, compile_mode
        L = dict(ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, embed_dim=embed_dim)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = BasicLayer(dim * 4, heads[2], num_blocks=num_blocks[2], group=group // 2, **L)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = BasicLayer(dim * 2, heads[1], num_blocks=num_blocks[1], group=group // 2, **L)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = BasicLayer(dim * 2, heads[0], num_blocks=num_blocks[0], group=group, **L)
        self.refinement = BasicLayer(dim * 2, heads[0], num_blocks=num_refinement_blocks, group=group, **L)
        self.output = nn.Conv2d(dim * 2, out_channels, 3, 1, 1, bias=bias)
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": self.precision}

    def forward(self, inp, noise=None):
        return self._forward_fast(inp, noise) if self.fast else self._forward_plain(inp, noise)

    def _forward_plain(self, inp, noise=None):
        h, w = inp.shape[-2:]
        x = self._pad8(inp)
        p1, p2, p3 = self.priors(self.prior(x, noise))
        e1, e2, e3, lat = self.encode(x, p1, p2, p3)
        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)), p2)
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)), p2)
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1), p1)
        d1 = self.refinement(d1, p1)
        return (self.output(d1) + x)[..., :h, :w]

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike (the fast matrices are derived
        from the weights and carry no gradients)."""
        return self._forward_plain(x)

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast matrices of every block from the loaded weights (called after load_state_dict), and
        draw the prior's start noise once (the same seeded draw as dbis, on the GPU if there is one)."""
        for m in self.modules():
            if isinstance(m, TransformerBlock):
                FB.prepare_block(m)
            elif isinstance(m, HIM):
                FB.prepare_him(m)
        dev = self.output.weight.device
        if dev.type == "cpu" and torch.cuda.is_available():
            dev = torch.device("cuda")
        self._draw_noise(dev)

    def _draw_noise(self, dev):
        for dt, s in ((torch.float32, "32"), (torch.float16, "16")):
            self.register_buffer(f"_noise{s}", self.start_noise(1, dt, dev), persistent=False)

    def _start(self, b, dt, dev):
        """The seeded start of the prior for b frames (each frame its own seed-`seed` draw, so all are equal)."""
        if self._noise32.device != dev:
            self._draw_noise(dev)
        n = self._noise16 if dt == torch.float16 else self._noise32
        return n.expand(b, -1, -1)

    def _prior_fast(self, x, noise=None):
        """The same sampler as encoder.prior (under the caller's autocast), with the coefficients as python floats
        and the start noise from the buffer."""
        c = self.le_dm(x)
        b, n = c.shape[:2]
        dev = x.device
        k = self.coefs
        if self.ldm:
            x = self._start(b, torch.float32, dev) if noise is None else noise
            for i in reversed(range(self.timesteps)):
                x0 = self.denoise(x, c, torch.full((b, n), i, device=dev, dtype=torch.long))
                c1 = torch.full((b, 1, 1), k["coef1"][i], device=dev, dtype=torch.float32)   # float32 as dbis
                c2 = torch.full((b, 1, 1), k["coef2"][i], device=dev, dtype=torch.float32)
                x = c1 * x0 + c2 * x
            return x
        x = self._start(b, c.dtype, dev) if noise is None else noise
        for i in reversed(range(self.timesteps)):
            eps = self.denoise(x, c, torch.full(x.shape, i + 1, device=dev, dtype=torch.long))
            x0 = (k["s_recip"][i] * x - k["s_recipm1"][i] * eps).clamp(-1.0, 1.0)
            x = k["coef1"][i] * x0 + k["coef2"][i] * x
        return x

    def _forward_fast(self, inp, noise=None):
        h, w = inp.shape[-2:]
        dev = inp.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        x = self._pad8(inp.float())
        p1, p2, p3 = self.priors(self._prior_fast(x, noise))            # the prior side under the caller's autocast
        with torch.autocast(dev, enabled=False):
            p1, p2, p3 = p1.float(), p2.float(), p3.float()
            t = FB.conv_nhwc(self.patch_embed.proj, x.to(dt).permute(0, 2, 3, 1).contiguous(), dt)
            e1 = FB.layer_forward(self.encoder_level1, t, p1, dt)
            e2 = FB.layer_forward(self.encoder_level2, FB.down(self.down1_2, e1, dt), p2, dt)
            e3 = FB.layer_forward(self.encoder_level3, FB.down(self.down2_3, e2, dt), p2, dt)
            lat = FB.layer_forward(self.latent, FB.down(self.down3_4, e3, dt), p3, dt)
            d3 = FB.linear_nhwc(self.reduce_chan_level3, torch.cat([FB.up(self.up4_3, lat, dt), e3], -1), dt)
            d3 = FB.layer_forward(self.decoder_level3, d3, p2, dt)
            d2 = FB.linear_nhwc(self.reduce_chan_level2, torch.cat([FB.up(self.up3_2, d3, dt), e2], -1), dt)
            d2 = FB.layer_forward(self.decoder_level2, d2, p2, dt)
            d1 = FB.layer_forward(self.decoder_level1, torch.cat([FB.up(self.up2_1, d2, dt), e1], -1), p1, dt)
            r = FB.layer_forward(self.refinement, d1, p1, dt)
            y = FB.conv_nhwc(self.output, r, dt).permute(0, 3, 1, 2).float() + x
            return y[..., :h, :w].contiguous()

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
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size (RealBlur has many)
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        fwd = getattr(self, "_compiled", None)
        if not self.fast:
            return super()._run_images(t, o)
        if fwd is None or not getattr(self, "_use_compiled", True):
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        # the replicate padding to a multiple of 8 done here (the forward then pads nothing), so frames of nearly the
        # same size share one compiled graph
        h, w = t.shape[-2:]
        t = F.pad(t, (0, -w % self.mult, 0, -h % self.mult), mode="replicate")
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()


def fold(g, le_dm, d):
    """The authors' state dicts (key "params" of net_g.pth, net_le_dm.pth, net_d.pth) -> the state dict of HIDiff.
    Only renames: net_g keys stay, down_k.1 / down_k.3 (the two Linears of the Rearrange Sequential) become
    down_k.tok / down_k.ch, net_le_dm goes under le_dm., net_d under denoise."""
    out = {}
    for k, v in g.items():
        for m in ("down_1", "down_2"):
            k = k.replace(f"{m}.1.", f"{m}.tok.").replace(f"{m}.3.", f"{m}.ch.")
        out[k] = v
    out.update({f"le_dm.{k}": v for k, v in le_dm.items()})
    out.update({f"denoise.{k}": v for k, v in d.items()})
    return {k: v.float().contiguous() for k, v in out.items()}
