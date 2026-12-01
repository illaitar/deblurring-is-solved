"""DeblurDiNAT (Liu et al., "DeblurDiNAT: A Compact Model with Exceptional Generalization and Visual Fidelity on Unseen
Domains", arXiv 2403.13163) for inference: dbis-DeblurDiNAT-L.

Architecture and weights by the authors: https://github.com/HanzhouLiu/DeblurDiNAT (commit
134afc16837c5b14fc540bf0eef937b98e4f22d1), MIT License, Copyright (c) 2024 Hanzhou Liu. This package is a
re-implementation in plain PyTorch.

The authors use NATTEN 0.14.6 (NeighborhoodAttention2D, CUDA kernels). Here it is a gather-based PyTorch version with
the same window-start, dilation and relative-position-bias rules (blocks/neighborhood.py); it is slower than NATTEN.

Layout:
  net.py        DeblurDiNAT (NADeblurPlus): encoder, multi-scale fusion, decoder; fold()
  encoder.py    DeblurDiNATEncoder: conv Embeddings + the two multi-scale LGFFs (features at 1, 1/2, 1/4)
  blocks/       neighborhood.py (dilated neighborhood attention), transblock.py (LayerNorm, GDFN, DMFN, LGFF, TransBlock)
"""
from .encoder import DeblurDiNATEncoder
from .net import DeblurDiNAT, fold

ENCODER = "DeblurDiNATEncoder"
ENCODER_PREFIX = ""
__all__ = ["DeblurDiNAT", "DeblurDiNATEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
