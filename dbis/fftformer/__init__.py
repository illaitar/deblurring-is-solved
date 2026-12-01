"""FFTformer (Kong, Dong, Ma, Pan, "Efficient Frequency Domain-based Transformers for High-Quality Image Deblurring",
CVPR 2023) for inference: dbis-FFTformer and the ID-Blau retrainings of the same architecture.

Architecture and weights by the authors: https://github.com/kkkls/FFTformer (commit 01306b5d4072146a011c8c6e9d4927cf4607f1d5),
MIT License, Copyright (c) 2023 kkkls. RealBlur-J/-R checkpoints: released by the FFTformer authors (Google Drive).
ID-Blau checkpoints (Wu et al., "ID-Blau: Image Deblurring by Implicit Diffusion-based reBLurring AUgmentation",
CVPR 2024, https://github.com/plusgood-steven/ID-Blau): the license of that repository is not stated in our copy;
treat its weights as research use only until clarified.
This package is a re-implementation in plain PyTorch (no einops, no basicsr); weight names are the authors'.

Layout:
  net.py        FFTformer (restore()), fold() (a copy with "module." stripped)
  encoder.py    FFTformerEncoder: patch_embed and encoder levels 1-3 (features at 1, 1/2, 1/4)
  blocks/       norm.py (channel LayerNorm), frequency.py (DFFN, FSAS on 8x8 patch spectra),
                block.py (TransformerBlock, Fuse, resampling stages)
"""
from .encoder import FFTformerEncoder
from .net import FFTformer, fold

ENCODER = "FFTformerEncoder"
ENCODER_PREFIX = ""
__all__ = ["FFTformer", "FFTformerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
