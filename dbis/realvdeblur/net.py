"""The full network of RealVDeblur: RealVDeblur (Wan2.1 VAE per frame, the blurry-latent patch embedding, the
one-step Wan2.1 DiT with LoRA and the Temporal Window Mask; restore() of dbis/restore.py) and fold() (the three
checkpoints -> one state dict). See dbis/realvdeblur/__init__.py."""
import torch
import torch.nn as nn

from ..restore import Restorer
from .blocks.dit import WanDiT
from .blocks.lora import LoRALinear
from .blocks.vae import WanVideoVAE

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def flow_match_sigmas(steps=1, shift=5.0, sigma_min=0.0, sigma_max=1.0, denoising_strength=1.0):
    """FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True).set_timesteps(steps): sigmas (float32)."""
    sigma_start = sigma_min + (sigma_max - sigma_min) * denoising_strength
    s = torch.linspace(sigma_start, sigma_min, steps + 1)[:-1]
    return shift * s / (1 + (shift - 1) * s)


class RealVDeblur(Restorer, nn.Module):
    """Video restoration by one-step diffusion (DMD) on Wan2.1-T2V-1.3B.
    forward(x [B, T, 3, H, W] in [0, 1], H and W multiples of 16) -> [B, T, 3, H, W]: per clip, as the authors'
    RealVDeblurPipeline.__call__ with num_frames = T, seed, one step: the frames on the 8-bit grid (the pipeline takes
    PIL frames) mapped to [-1, 1], each encoded alone by the VAE, the latents through blurry_patch_embedding added to
    the DiT tokens of Gaussian noise (torch.randn on the CPU with a generator seeded `seed`, float32, then cast), one
    flow-matching step at sigma 1 (latents = noise - velocity), each frame decoded alone, clamped, and turned into 8-bit
    values as the pipeline's PIL output does ((y + 1) * 127.5, clip, truncation): quantize=True returns those values / 255.
    The whole network runs in `dtype` (the pipeline's torch_dtype, no autocast): "bfloat16" is the authors' default and
    the benchmark preset, "float32" and "float16" the other choices. The first call casts the weights to that dtype on
    their device and merges the LoRA factors there (as the authors do after loading); restore()'s precision option does
    not apply (keep "fp32").
    restore(frames): window None (default, the benchmark) = the whole clip in one call; window n = clips of n frames
    that do not overlap (the last one moved back to end at the last frame). The noise of a frame depends on the clip
    length, so outputs are the benchmark's only for whole sequences. Frames are padded to a multiple of 16 by
    replication and cropped back (the authors centre-crop instead; 1280x720, 720x1280 and 640x480 need neither)."""
    kind = "video"
    min_frames = 1
    train_checkpoint = ("DiTBlock",)

    def __init__(self, dtype="bfloat16", seed=0, steps=1, temporal_window_size=21, gather_gib=16.0, quantize=True):
        super().__init__()
        if dtype not in DTYPES:
            raise ValueError(f"dtype: one of {sorted(DTYPES)}, not {dtype!r}")
        self.dtype_name, self.seed, self.steps = dtype, seed, steps
        self.gather_gib, self.quantize = gather_gib, quantize
        self.dit = WanDiT(temporal_window_size=temporal_window_size)
        self.vae = WanVideoVAE()
        self.blurry_patch_embedding = nn.Conv3d(16, 1536, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.register_buffer("prompt_emb", torch.zeros(1, 512, 4096))     # the fixed text embedding (no T5 needed)
        self._ready = False

    # ------------------------------------------------------------ the authors' order: cast, move, merge the LoRA
    @torch.no_grad()
    def _prepare(self):
        if self._ready:
            return
        self.to(DTYPES[self.dtype_name])
        for m in self.dit.modules():
            if isinstance(m, LoRALinear):
                m.merge()
        self._ready = True

    def _chunk_threshold(self, f, h, w):
        """eval/adapters/nb_realvdeblur.py _set_chunking: the windowed K / V of all frames are gathered at once (the
        code's own threshold, 180 frames) unless that takes more than gather_gib GiB; then every block runs its chunked
        path (threshold 0). The same maths."""
        win = min(self.dit.temporal_window_size, f)
        gib = f * win * (h // 16) * (w // 16) * self.dit.dim * self.dit.patch_embedding.weight.element_size() / 2 ** 30
        return 0 if (win < f and gib > self.gather_gib) else 180

    def _clip(self, x):
        """One clip [T, 3, H, W] in [0, 1] -> [T, 3, H, W] (float32)."""
        dt, dev = DTYPES[self.dtype_name], x.device
        T, _, H, W = x.shape
        u8 = torch.floor(x.clamp(0, 1) * 255.0 + 0.5)                       # the PIL frames of the pipeline's input
        v = u8.to(dt) * (2 / 255) + (-1)                                     # preprocess_image: [0, 255] -> [-1, 1]
        video = v.permute(1, 0, 2, 3)[None]                                  # 'B C T H W'
        frames = video.permute(0, 2, 1, 3, 4).reshape(T, 3, 1, H, W)       # '(b t) c 1 h w'
        lat = torch.stack([self.vae.model.encode(frames[i][None])[0] for i in range(T)]).to(dtype=dt, device=dev)
        lat = lat.reshape(1, T, *lat.shape[1:2], *lat.shape[3:]).permute(0, 2, 1, 3, 4)   # '(b t) c 1 h w -> b c t h w'
        cond = self.blurry_patch_embedding(lat)
        cond = cond.flatten(2).transpose(1, 2).contiguous()                  # 'b c f h w -> b (f h w) c'
        g = torch.Generator("cpu").manual_seed(self.seed)
        noise = torch.randn((1, 16, T, H // 8, W // 8), generator=g, device="cpu", dtype=torch.float32)
        latents = noise.to(dtype=dt, device=dev)
        context = self.prompt_emb.to(dev, dtype=dt)
        sigmas = flow_match_sigmas(self.steps)
        thr = self._chunk_threshold(T, H, W)
        for i, sigma in enumerate(sigmas):
            timestep = (sigma * 1000).unsqueeze(0).to(dtype=dt, device=dev)
            v_pred = self.dit(latents, timestep, context, cond, thr)
            sigma_next = sigmas[i + 1] if i + 1 < len(sigmas) else 0
            latents = latents + v_pred * (sigma_next - sigma)
        z = latents.permute(0, 2, 1, 3, 4).reshape(T, 16, 1, H // 8, W // 8)   # 'b c t h w -> (b t) c 1 h w'
        out = torch.stack([self.vae.model.decode(z[i][None])[0] for i in range(T)])   # [T, 3, 1, H, W] in [-1, 1]
        out = out[:, :, 0]
        if not self.quantize:
            return ((out.float() + 1) / 2)
        img = ((out - (-1)) * (255 / 2)).clip(0, 255)                        # vae_output_to_image
        return img.to(torch.uint8).float().div_(255.0)

    def forward(self, x):
        self._prepare()
        if x.shape[-2] % 16 or x.shape[-1] % 16:
            raise ValueError(f"H and W must be multiples of 16 (restore() pads), got {tuple(x.shape[-2:])}")
        return torch.stack([self._clip(c) for c in x])

    # ------------------------------------------------------------ restore() (dbis/restore.py)
    def _defaults(self):
        return {"tile": None, "tile_overlap": 0, "window": None, "batch": 1, "precision": "fp32"}

    def _check(self, o):
        if o["tile"] is not None:
            raise ValueError("RealVDeblur runs on whole frames (tile=None)")
        if o["precision"] != "fp32":
            raise ValueError("RealVDeblur runs in its own dtype (model args dtype; bfloat16 = the benchmark): "
                             "precision does not apply")

    def _pad(self, x):
        return 16, 16

    def _plan(self, t, n):
        if n is None or t <= n:
            return [(0, t, 0, t)]
        plan = [(i * n, i * n + n, i * n, i * n + n) for i in range(t // n)]
        if t % n:
            plan.append((t - n, t, (t // n) * n, t))
        return plan

    def _window(self, x, o):
        with torch.no_grad():
            return self.forward(x).float()


def fold(lora_sd, dit_sd, vae_sd):
    """realvdeblur_dmd.safetensors (LoRA pairs, pipe.blurry_patch_embedding.*, prompt_emb), then the Wan2.1-T2V-1.3B
    files diffusion_pytorch_model.safetensors and Wan2.1_VAE.pth, in this order -> the state dict of RealVDeblur:
    dit.* (the base weights, float32), dit.<module>.lora_up / lora_down (lora_B / lora_A, bfloat16 values stored as
    float32: exact), vae.model.*, blurry_patch_embedding.*, prompt_emb. Nothing is merged here: the merge depends on the
    dtype the network runs in and is done by the network (blocks/lora.py), as by the authors."""
    out = {}
    for k, v in dit_sd.items():
        k = k[len("model."):] if k.startswith("model.") else k
        out[f"dit.{k}"] = v.float()
    for k, v in vae_sd.get("model_state", vae_sd).items():
        out[f"vae.model.{k}"] = v.float()
    pre = "pipe.blurry_patch_embedding."
    for k, v in lora_sd.items():
        if k == "prompt_emb":
            out["prompt_emb"] = v.float()
        elif k.startswith(pre):
            out[f"blurry_patch_embedding.{k[len(pre):]}"] = v.float()
        elif ".lora_A." in k or ".lora_B." in k:
            name = k.split(".lora_")[0]                                    # blocks.N.self_attn.q
            name = name[len("diffusion_model."):] if name.startswith("diffusion_model.") else name
            out[f"dit.{name}.{'lora_up' if '.lora_B.' in k else 'lora_down'}"] = v.float()
        else:
            raise KeyError(f"unexpected key in the RealVDeblur checkpoint: {k}")
    return out
