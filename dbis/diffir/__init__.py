"""DiffIR (Xia et al., "DiffIR: Efficient Diffusion Model for Image Restoration", ICCV 2023), motion deblurring
release (DiffIR-demotionblur, DiffIRS2) for inference: dbis-DiffIR.

Architecture and weights by the authors: https://github.com/Zj-BinXia/DiffIR (commit
293f86cdf313914ea0ffb2457ed032e4f1bd9dd2), Apache License 2.0 (LICENSE of the repository). This package is a
re-implementation in plain PyTorch (no basicsr, ldm or einops).

DiffIRS2: CPEN encodes the blurry frame into a condition; 4 DDPM mean steps (x0 prediction, no added noise) from a
Gaussian 256-vector give the IPR that scales and shifts the features in every block of the DIRformer (a Restormer-like
U-Net). The Gaussian start is drawn from a generator seeded 0 for every frame, as the benchmark adapter does, so the
output is deterministic.

Layout: net.py (DiffIR, DIRformer, fold), encoder.py (DiffIRS2Encoder: prior + DIRformer encoder half),
blocks/transformer.py (DIRformer blocks), blocks/prior.py (CPEN, denoise MLP, DDPM schedule).
"""
from .encoder import DiffIRS2Encoder
from .net import DiffIR, fold

ENCODER = "DiffIRS2Encoder"
ENCODER_PREFIX = ""
__all__ = ["DiffIR", "DiffIRS2Encoder", "fold", "ENCODER", "ENCODER_PREFIX"]
