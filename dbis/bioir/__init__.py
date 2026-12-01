"""BioIR (Cui et al., "Bio-inspired image restoration", NeurIPS 2025) for inference: dbis-BioIR.

Architecture and weights by the authors: https://github.com/c-yn/BioIR (commit ff61e477ecf64db2731ef080a1e586f3f9d4248d),
MIT License, Copyright (c) 2025 Yuning Cui. This package is a re-implementation in plain PyTorch of
All_in_One/net/model.py (no einops). Checkpoint: BioIR5D.ckpt of the All_in_One five-degradation release (one blind
model for denoising, deraining, dehazing, deblurring (GoPro) and low-light), weights unchanged.

Layout (the same for every method of dbis):
  net.py        the full network: BioIR (restore()), fold() (the authors' checkpoint -> the state dict of BioIR)
  encoder.py    BioIREncoder: patch embedding and the three encoder levels (features at 1, 1/2, 1/4)
  blocks/       attblock.py: AttBlock (LayerNorm, AttModule with L2H / H2L, gated FFN); resize.py: Down/Upsample, Fuse
"""
from .encoder import BioIREncoder
from .net import BioIR, fold

ENCODER = "BioIREncoder"
ENCODER_PREFIX = ""
__all__ = ["BioIR", "BioIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
