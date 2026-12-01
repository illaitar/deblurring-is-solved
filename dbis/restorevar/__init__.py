"""RestoreVAR (Rajagopalan, Narayan, Patel, "RestoreVAR: Visual Autoregressive Generation for All-in-One Image
Restoration", ICLR 2026) for inference: dbis-RestoreVAR.

Architecture and weights by the authors: https://github.com/sudraj2002/RestoreVAR (commit
4ffe8880ab5af5bc4469848bceba7ecbbe0aadf5), weights https://huggingface.co/Sudarshan2002/RestoreVAR (restorevar.pth,
vae_restorevar.ckpt). The repository states no license (no LICENSE file, none in the README): all rights stay with the
authors; use of the code and weights beyond research reproduction needs their permission. Built on VAR (Tian et al.,
https://github.com/FoundationVision/VAR, MIT License, Copyright (c) 2024 FoundationVision) and RoPE code from VARSR.
This package is a re-implementation in plain PyTorch.

dbis-RestoreVAR gives the outputs of the authors' models/var.py (autoregressive_infer_cfg: greedy argmax next-scale
prediction, depth 16, patch_nums 1 2 3 4 6 9 13 18 24 32, latent refiner) as the benchmark runs it: the 8-bit frame is
resized to 512 x 512 with PIL's Lanczos, restored at 512 x 512, and the float output resized back to the frame size with
PIL's Lanczos (mode "F"). Both resizes are re-implemented in torch (blocks/pil_resize.py). The checkpoint is trained on
a mix of restoration tasks (all-in-one), not on GoPro alone.

Layout:
  net.py        RestoreVAR (restore()), fold(var_sd, vae_sd)
  encoder.py    RestoreVAREncoder: the multi-scale VQ-VAE (weights under "vae."), its encoder features
  blocks/       vqvae.py (VQ-VAE encoder, decoder, codebook, phi), var_block.py (VAR block with cross-attention, RoPE),
                refiner.py (latent refiner), pil_resize.py (PIL Lanczos in torch)
"""
from .encoder import RestoreVAREncoder
from .net import RestoreVAR, fold

ENCODER = "RestoreVAREncoder"
ENCODER_PREFIX = ""
__all__ = ["RestoreVAR", "RestoreVAREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
