"""DA-RCOT (Tang et al., "Degradation-Aware Residual-Conditioned Optimal Transport for Unified Image Restoration",
IEEE TPAMI 2025) for inference: dbis-DA-RCOT, the 5D all-in-one MRCNet (noise, haze, rain, GoPro blur, low light).

Architecture and weights by the authors: https://github.com/xl-tang3/DA-RCOT (commit
9a42bf423b6fa1852d088d0ac866db4d2bd7779e), MIT License, Copyright (c) 2025 Xiaole Tang. The network is built on
Restormer / PromptIR blocks (Zamir et al., CVPR 2022; Potlapalli et al., NeurIPS 2023). This package is a
re-implementation in plain PyTorch.

Layout:
  net.py        DARCOT (MRCNet(decoder=True), restore()), fold() (identity on names)
  encoder.py    DARCOTEncoder: patch embedding, encoder levels 1-3, latent (1, 1/2, 1/4, 1/8)
  blocks/       restormer.py: LayerNorm, MDTA, GDFN, TransformerBlock, resizers
"""
from .encoder import DARCOTEncoder
from .net import DARCOT, fold

ENCODER = "DARCOTEncoder"
ENCODER_PREFIX = ""
__all__ = ["DARCOT", "DARCOTEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
