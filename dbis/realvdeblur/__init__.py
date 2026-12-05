"""RealVDeblur (Jin et al., "RealVDeblur: One-Step Diffusion for Generalizable Real-World Video Deblurring", arXiv
2607.20628, 2026) for inference: dbis-RealVDeblur-OmniBlur.

Credits and licenses
  RealVDeblur  https://github.com/OpenImagingLab/RealVDeblur (commit 63a2eb0), checkpoint realvdeblur_dmd.safetensors
               (Hugging Face RBJin/RealVDeblur: LoRA rank 64 on 300 linear layers of the DiT, the blurry-latent patch
               embedding, the fixed prompt embedding). The repository states NO license (no LICENSE file, no terms in
               the README): its code and weights carry no stated terms of use.
  Wan2.1       Wan-AI, Wan2.1-T2V-1.3B (https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B, https://github.com/Wan-Video/Wan2.1),
               Apache License 2.0: the base DiT (diffusion_pytorch_model.safetensors) and VAE (Wan2.1_VAE.pth); the
               RealVDeblur code builds them with DiffSynth-Studio's implementation (Apache-2.0).
This package is a re-implementation in plain PyTorch of the authors' inference path (inference.py and
model/src/realvdeblur_pipeline.py with --enable_twm --temporal_window_size 21, one step, seed 0), without einops,
flash-attn or the authors' repository; attention is torch's scaled_dot_product_attention, as the authors' code uses
when flash-attn is not installed (the benchmark environment).

The network: every frame is encoded alone by the Wan2.1 VAE (latents at 1/8), patch-embedded and added to the DiT
tokens of seeded Gaussian noise; the 30-block DiT (fixed text embedding, timestep 1000) predicts the flow-matching
velocity, one step gives the latents, every frame is decoded alone. Self-attention is global for clips up to 21 frames
and windowed beyond (Temporal Window Mask: each frame attends to a 21-frame window centred on it, clamped at the ends).
Trained on OmniBlur (about 2,000 3DGS scenes and 3,000 high-frame-rate videos incl. 20 GoPro and 240 REDS-train
scenes); label OmniBlur.

The benchmark ran the authors' default, bfloat16 (pipeline dtype, no autocast): args dtype="bfloat16"; "float32" is
the other checked setting. The LoRA factors are kept beside the base weights in the weight file and merged by the
network at its first call in its own dtype on its own device, exactly as the authors merge them (a merge in float32
would not give the bfloat16 weights of the benchmark run). Outputs are the 8-bit values of the authors' PIL frames
(truncation of (y + 1) * 127.5) divided by 255 (quantize=True).

fold(lora_sd, dit_sd, vae_sd) takes the three checkpoints in this order (the source realvdeblur_dmd.safetensors, then
its extras diffusion_pytorch_model.safetensors and Wan2.1_VAE.pth); two of them are .safetensors files, which
dbis.convert has to read with safetensors.torch.load_file.

Layout (the same for every method of dbis):
  net.py        the full network: RealVDeblur (restore()), fold()
  encoder.py    RealVDeblurEncoder: the Wan2.1 VAE encoder (weights vae.model.encoder.*)
  blocks/       vae.py (Wan2.1 VAE, the one-frame path), dit.py (Wan2.1 DiT with the Temporal Window Mask),
                lora.py (linear layer with LoRA factors and their merge)
"""
from .encoder import RealVDeblurEncoder
from .net import RealVDeblur, fold

ENCODER = "RealVDeblurEncoder"       # dbis.load_encoder: the encoder class and the prefix of its weights in the state dict
ENCODER_PREFIX = "vae.model.encoder."
__all__ = ["RealVDeblur", "RealVDeblurEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
