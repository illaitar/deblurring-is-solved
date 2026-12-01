"""The full network of DiffIR (S2, motion deblurring): DiffIR (the encoder of encoder.py, then the DIRformer decoder;
restore() of dbis/restore.py) and fold() (the authors' checkpoint -> our state dict). See dbis/diffir/__init__.py.
DiffIR(fast=True) is dbisf-DiffIR: the same weights, run by blocks/fast.py."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..restore import Restorer
from .blocks import fast as FB
from .blocks.transformer import TransformerBlock, Upsample, run
from .encoder import DIRformerEncoder, DiffIRS2Encoder, _level


class DIRformer(DIRformerEncoder):
    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(3, 5, 6, 6), num_refinement_blocks=4,
                 heads=(1, 2, 4, 8), ffn_expansion_factor=2, bias=False, LayerNorm_type="WithBias"):
        super().__init__(inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias, LayerNorm_type)
        a = (ffn_expansion_factor, bias, LayerNorm_type)
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = _level(dim * 4, num_blocks[2], heads[2], *a)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = _level(dim * 2, num_blocks[1], heads[1], *a)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = _level(dim * 2, num_blocks[0], heads[0], *a)
        self.refinement = _level(dim * 2, num_refinement_blocks, heads[0], *a)
        self.output = nn.Conv2d(dim * 2, out_channels, 3, 1, 1, bias=bias)

    def forward(self, inp, k_v):
        e1, e2, e3, lat = self.encode(inp, k_v)
        d3 = run(self.decoder_level3, self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)), k_v)
        d2 = run(self.decoder_level2, self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)), k_v)
        d1 = run(self.decoder_level1, torch.cat([self.up2_1(d2), e1], 1), k_v)
        return self.output(run(self.refinement, d1, k_v)) + inp

    def forward_fast(self, x, kv, dt):
        """dbisf: x [B, 3, H, W] float32 (padded), kv [B, N] the stacked kernel outputs of the IPR -> float32."""
        t = FB.conv_nhwc(self.patch_embed.proj, x.to(dt).permute(0, 2, 3, 1).contiguous(), dt)
        e1 = FB.stage_forward(self.encoder_level1, t, kv, dt)
        e2 = FB.stage_forward(self.encoder_level2, FB.down(self.down1_2, e1, dt), kv, dt)
        e3 = FB.stage_forward(self.encoder_level3, FB.down(self.down2_3, e2, dt), kv, dt)
        lat = FB.stage_forward(self.latent, FB.down(self.down3_4, e3, dt), kv, dt)
        d3 = FB.linear_nhwc(self.reduce_chan_level3, torch.cat([FB.up(self.up4_3, lat, dt), e3], -1), dt)
        d3 = FB.stage_forward(self.decoder_level3, d3, kv, dt)
        d2 = FB.linear_nhwc(self.reduce_chan_level2, torch.cat([FB.up(self.up3_2, d3, dt), e2], -1), dt)
        d2 = FB.stage_forward(self.decoder_level2, d2, kv, dt)
        d1 = FB.stage_forward(self.decoder_level1, torch.cat([FB.up(self.up2_1, d2, dt), e1], -1), kv, dt)
        r = FB.stage_forward(self.refinement, d1, kv, dt)
        return FB.conv_nhwc(self.output, r, dt).permute(0, 3, 1, 2).float() + x


class DiffIR(Restorer, DiffIRS2Encoder):
    """DiffIRS2 of the GoPro release (Deblurring-DiffIRS2.pth, options/test_DiffIRS2.yml). forward(x) takes
    [B, 3, H, W] in [0, 1], any H, W (replicate-padded to a multiple of 8 and cropped back, as the benchmark adapter
    does; the authors' test has no padding). The prior is sampled from a fixed seed per frame (seed=0), so the output
    is deterministic and equals the leaderboard run. restore() defaults: the whole frame, one frame per call, fp16 autocast (the leaderboard run).
    fast=True (dbisf-DiffIR): the same weights and state dict, run on channels-last token maps with the prior's
    modulation merged into the LayerNorms, all 76 kernel layers as one product, MDTA as one Gram matrix and one product
    per block, the Gaussian start vector drawn once (blocks/fast.py); restore() compiles it by default
    (torch.compile, mode "max-autotune")."""
    kind = "image"
    train_checkpoint = ("TransformerBlock",)

    def __init__(self, n_encoder_res=5, inp_channels=3, out_channels=3, dim=48, num_blocks=(3, 5, 6, 6),
                 num_refinement_blocks=4, heads=(1, 2, 4, 8), ffn_expansion_factor=2, bias=False,
                 LayerNorm_type="WithBias", n_denoise_res=1, linear_start=0.1, linear_end=0.99, timesteps=4, seed=0,
                 fast=False, compile_mode="max-autotune"):
        super().__init__(n_encoder_res, inp_channels, dim, num_blocks, heads, ffn_expansion_factor, bias,
                         LayerNorm_type, n_denoise_res, linear_start, linear_end, timesteps, seed)
        self.G = DIRformer(inp_channels, out_channels, dim, num_blocks, num_refinement_blocks, heads,
                           ffn_expansion_factor, bias, LayerNorm_type)
        self.fast, self.compile_mode = fast, compile_mode
        if fast:
            self.register_load_state_dict_post_hook(lambda m, _: m.prepare())

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp16"}   # leaderboard: fp16 autocast

    def forward(self, x, noise=None):
        if self.fast:
            return self._forward_fast(x, noise)
        h, w = x.shape[-2:]
        xp = self.pad(x)
        return self.G(xp, self.prior(xp, noise))[..., :h, :w]

    # ---------------------------------------------------------------- dbisf
    @torch.no_grad()
    def prepare(self):
        """dbisf: derive the fast matrices from the loaded weights (called after load_state_dict) and draw the
        Gaussian start vector of the prior once (the same draw dbis makes for every frame)."""
        FB.prepare(self, [m for m in self.modules() if isinstance(m, TransformerBlock)])
        self._make_noise(self._kall.device)

    def _make_noise(self, dev):
        g = torch.Generator(device=dev)
        n = torch.randn((1, 256), generator=g.manual_seed(self.seed), device=dev)
        self.register_buffer("_noise0", n, persistent=False)

    def restore(self, frames, *, compile=None, **kw):
        """dbisf compiles by default (compile=False runs it eager); dbis runs eager by default."""
        if compile is None:
            compile = self.compile_mode if self.fast else False
        object.__setattr__(self, "_use_compiled", bool(compile))    # this call: the compiled graph or eager
        dev = self._kall.device if self.fast else frames.device
        if self.fast and frames.device != dev and frames.numel() <= 1 << 26:
            # dbisf: frames on the host are restored on the model's device and only the result comes back (the uint8
            # rounding on the host took 2x the network's time); the same numbers, on the device of `frames`
            return super().restore(frames.to(dev), compile=compile, **kw).to(frames.device)
        return super().restore(frames, compile=compile, **kw)

    def _compile(self, mode):
        if getattr(self, "_compiled", None) is None:
            cfg = torch._dynamo.config
            key = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
            setattr(cfg, key, max(getattr(cfg, key), 64))     # one graph per frame size
            object.__setattr__(self, "_compiled", torch.compile(self.forward, mode=mode, dynamic=False))

    def _run_images(self, t, o):
        if not self.fast:
            return super()._run_images(t, o)
        if self._noise0.device != t.device:     # the start vector is drawn on the device it is used on (as dbis)
            self._make_noise(t.device)
        t = t.contiguous()                      # frames given as permuted HWC arrays: one graph, the fast layout
        fwd = getattr(self, "_compiled", None)
        if fwd is None or not getattr(self, "_use_compiled", True):       # eager, also after an earlier compiled call
            with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
                return self.forward(t).float()
        # the replicate padding to a multiple of 8 done here (the forward then pads nothing), so that frames of nearly
        # the same size share one compiled graph
        h, w = t.shape[-2:]
        t = self.pad(t)
        torch.compiler.cudagraph_mark_step_begin()       # CUDA graphs (mode max-autotune): the output is copied out
        with torch.autocast(t.device.type, dtype=torch.float16, enabled=o["precision"] == "fp16"):
            return fwd(t)[..., :h, :w].float().clone()

    def _forward_fast(self, x, noise=None):
        h, w = x.shape[-2:]
        dev = x.device.type
        dt = torch.float16 if torch.is_autocast_enabled(dev) else torch.float32
        b = x.shape[0]
        if noise is None:
            noise = self._noise0.expand(b, -1)
        with torch.autocast(dev, enabled=False):
            xp = self.pad(x.float()).contiguous()     # an HWC-strided input (restore of a permuted frame) runs 3x slower
            kv = FB.prior(self, xp, noise, dt) @ self._kall               # [B, N]: every block's scales and shifts
            return self.G.forward_fast(xp, kv, dt)[..., :h, :w].contiguous()

    def train_forward(self, x):
        """Training (dbis/train.py) runs the authors' graph for dbis and dbisf alike."""
        h, w = x.shape[-2:]
        xp = self.pad(x)
        return self.G(xp, self.prior(xp))[..., :h, :w]


def fold(sd):
    """The authors' state dict (key "params_ema" of Deblurring-DiffIRS2.pth) -> our state dict: drops diffusion.*
    (the same CPEN and denoise modules a second time, and the DDPM schedule buffers, recomputed in posterior_coefs)."""
    return {k: v.float().contiguous() for k, v in sd.items() if not k.startswith("diffusion.")}
