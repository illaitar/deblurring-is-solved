"""The full network of SLAIR: SLAIR (VA-VAE encoder of encoder.py -> posterior sample -> latent normalisation ->
LightningDiT-XL/1 velocity field integrated by 5-point Euler -> VA-VAE decoder with encoder-feature fusion; restore() of
dbis/restore.py) and fold() (the authors' four released files -> the state dict of SLAIR). See dbis/slair/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.dit import LightningDiT
from .blocks.vae import Decoder
from .encoder import CH, CH_MULT, Z, SLAIREncoder


class SLAIR(Restorer, SLAIREncoder):
    """Setting-II (5 tasks) SLAIR. forward(x) takes [B, 3, H, W] in [0, 1], any H, W (replicate-padded to 16 inside as
    the benchmark adapter does, cropped back) and returns the authors' 8-bit output (floor(127.5 y + 128) / 255).
    The posterior sample uses CPU noise from a generator seeded with `seed` for every frame (the benchmark reseeds
    torch with 0 before each frame), so outputs do not depend on the batch."""
    kind = "image"
    train_checkpoint = ("LightningDiTBlock", "ResnetBlock", "Fuse_sft_block_RRDB")

    def __init__(self, steps=5, seed=0, flow_threshold=1e-4):
        super().__init__()
        self.steps, self.seed, self.flow_threshold = steps, seed, flow_threshold
        self.post_quant_conv = nn.Conv2d(Z, Z, 1)
        self.decoder = Decoder(ch=CH, out_ch=3, ch_mult=CH_MULT, num_res_blocks=2, attn_resolutions=(16,),
                               resolution=256, z_channels=Z, num_fuse_block=2)
        self.dit = LightningDiT(input_size=32, patch_size=1, in_channels=Z, hidden_size=1152, depth=28, num_heads=16)
        self.register_buffer("lat_mean", torch.zeros(1, Z, 1, 1))     # setting-ii/5task-val.pt
        self.register_buffer("lat_std", torch.ones(1, Z, 1, 1))

    def _defaults(self):
        return {"tile": None, "tile_overlap": 32, "window": None, "batch": 1, "precision": "fp32"}

    def sample_ode(self, y):
        """transport Sampler.sample_ode (Linear path, velocity, euler on linspace(0, 1, steps), timestep_shift 1) with
        the authors' early exit when |v(y, 0)| / |y| < flow_threshold."""
        t = torch.linspace(0, 1, self.steps).to(y.device)
        x = y.clone()
        v = self.dit(x, torch.ones(x.size(0), device=y.device) * t[0], y)
        rel = (v.flatten(1).norm(dim=1, keepdim=True) / x.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-8)).mean()
        if rel < self.flow_threshold:
            return x
        for i in range(self.steps - 1):
            if i > 0:
                v = self.dit(x, torch.ones(x.size(0), device=y.device) * t[i], y)
            x = x + (t[i + 1] - t[i]) * v
        return x

    def forward(self, x):
        h0, w0 = x.shape[-2:]
        outs = []
        for xi in x.split(1):
            moments, feats = self.encode(self.pad(xi))
            mean, logvar = moments.chunk(2, dim=1)
            std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
            g = torch.Generator().manual_seed(self.seed)
            z = mean + std * torch.randn(mean.shape, generator=g).to(mean.device)
            y = (z - self.lat_mean) / self.lat_std
            s = self.sample_ode(y) * self.lat_std + self.lat_mean
            img = self.decoder(self.post_quant_conv(s), feats)
            outs.append((torch.clamp(127.5 * img + 128.0, 0, 255).floor() / 255.0)[..., :h0, :w0])
        return torch.cat(outs)


VAE_PREFIXES = ("encoder.", "decoder.", "quant_conv.", "post_quant_conv.")


def fold(dit, vavae, fusion, stats):
    """setting-ii/0100000.pt ["ema"], vavae.ckpt ["state_dict"], setting-ii/decoder.pt, setting-ii/5task-val.pt ->
    the state dict of SLAIR. Training-only parts of vavae.ckpt (loss, metrics, degradation classifier) are dropped;
    decoder.pt adds the decoder's fusion layers (keys decoder.fusion_layers.*), as tokenizer/vavae.py loads them."""
    out = {k: v for k, v in vavae.items() if k.startswith(VAE_PREFIXES)}
    for k, v in fusion.items():
        key = k if k.startswith("decoder.") else f"decoder.{k}"
        assert key not in out, k
        out[key] = v
    out.update({f"dit.{k}": v for k, v in dit.items()})
    out["lat_mean"], out["lat_std"] = stats["mean"], stats["std"]
    return {k: v.float().contiguous() for k, v in out.items()}
