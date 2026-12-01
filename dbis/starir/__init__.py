"""StarIR (Cui et al., "StarIR: Convolutional Image Restoration with Spatial-Frequency Fusion") for inference:
dbis-StarIR and dbis-StarIR-TLC.

Architecture and weights by the authors: https://github.com/c-yn/StarIR (commit fc5f3681f16e600a5777dcc284e2b7040fdb0caa),
MIT License, Copyright (c) 2024 Yuning Cui. This package is a re-implementation in plain PyTorch (no einops).

basesize=None: the plain network (global average pooling in the channel unit of every StarModule, as trained).
basesize=95: the authors' GoPro evaluation (evaluation_from_data.py): a local window mean of kernel
size * 95 // 256 at every scale (TLC-like), stateless here (recomputed for every input shape).

Layout:
  net.py       StarIR (restore()), fold() (the authors' checkpoint -> our state dict: same names)
  encoder.py   StarIREncoder: patch_embed, encoder_level1..3, down1_2, down2_3 (features at 1, 1/2, 1/4)
  blocks/      norm.py (LayerNorm), pool.py (the window mean), starblock.py (StarModule, DFFN, StarBlock),
               resize.py (patch embedding, Downsample, Upsample, Fuse)
"""
from .encoder import StarIREncoder
from .net import StarIR, fold

ENCODER = "StarIREncoder"
ENCODER_PREFIX = ""
__all__ = ["StarIR", "StarIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
