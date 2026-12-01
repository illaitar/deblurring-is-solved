"""MIRAGE (Ren et al., "MIRAGE: Efficient Degradation-agnostic Image Restoration via Channel-Wise Functional
Decomposition and Manifold Regularization", ICLR 2026) for inference: dbis-MIRAGE-S and dbis-MIRAGE-T.

Architecture and weights by the authors: https://github.com/Amazingren/MIRAGE (commit 926dc83646272a0d99b36f4bff496985ab064795),
MIT License, Copyright (c) 2026 BinRen. This package is a re-implementation in plain PyTorch (no einops, timm, fvcore).

Checkpoints: the all-in-one 5-degradation (5D) setting (noise, haze, rain, GoPro blur, low light), 5Deg_small.ckpt
(MIRAGE-S, dim 30) and 5Deg_tiny.ckpt (MIRAGE-T, dim 24); blind, no task prompt. The SPD contrastive head is a
training loss only; fold() drops its weights.

Layout:
  net.py        MIRAGE (restore()), fold()
  encoder.py    MIRAGEEncoder: patch embedding, encoder levels 1-3 and the latent level (1, 1/2, 1/4, 1/8)
  blocks/       norm.py (channel LayerNorm), gated.py (dynamic GatedCNNBlock), attention.py (three-branch mixer),
                transformer.py (TransformerBlock, FFN, resizing convs)
"""
from .encoder import MIRAGEEncoder
from .net import MIRAGE, fold

ENCODER = "MIRAGEEncoder"
ENCODER_PREFIX = ""
__all__ = ["MIRAGE", "MIRAGEEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
