"""HI-Diff (Chen et al., "Hierarchical Integration Diffusion Model for Realistic Image Deblurring", NeurIPS 2023) for
inference: dbis-HI-Diff (GoPro), dbis-HI-Diff-RealBlurJ, dbis-HI-Diff-RealBlurR.

Architecture and weights by the authors: https://github.com/zhengchen1999/HI-Diff (commit
b3bfd167997e27f8edd57681cf70e5031a0e35f2), Apache License 2.0 (repository LICENSE). The restoration network builds on
Restormer (https://github.com/swz30/Restormer); the RealBlur sampler on ldm/ddpm.py of the repository. This package is a
re-implementation in plain PyTorch.

Inference = HI_Diff_S2.test: the latent encoder le_dm turns the blurred frame into group x group condition tokens, the
denoiser samples the prior tokens from N(0, I) (GoPro: 8 steps of the authors' local eps sampler without variance;
RealBlur: 16 steps of the DDPM x0 sampler, posterior mean, no noise), and the Restormer-style U-Net uses the prior
through HIM cross-attention (group > 1 levels) or feature modulation (latent level). The start noise comes from a
generator seeded 100 per frame (manual_seed of the test yml, per frame as in the benchmark adapter).

Layout:
  net.py        HIDiff (restore()), fold(net_g, net_le_dm, net_d) -> our state dict (renames only)
  encoder.py    HIDiffEncoder: prior (le_dm, denoise, down_1, down_2), patch embedding, encoder levels 1-3, latent
  blocks/       transformer.py, prior.py
"""
from .encoder import HIDiffEncoder
from .net import HIDiff, fold

ENCODER = "HIDiffEncoder"
ENCODER_PREFIX = ""
__all__ = ["HIDiff", "HIDiffEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
