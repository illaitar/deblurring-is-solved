"""Stripformer (Tsai et al., "Stripformer: Strip Transformer for Fast Image Deblurring", ECCV 2022) for inference:
dbis-Stripformer and its RealBlur and ID-Blau variants.

Architecture and weights by the authors: https://github.com/pp00704831/Stripformer-ECCV-2022- (models/Stripformer.py).
License as the repository states it: an MIT-style license restricted to NON-COMMERCIAL use,
"Copyright (c) 2022 Fu-Jen Tsai" (the file also carries the BSD license of DeblurGANv2, whose training code it reuses).
The ID-Blau checkpoints (Wu et al., "ID-Blau: Image Deblurring by Implicit Diffusion-based reBLurring AUgmentation",
CVPR 2024, https://github.com/plusgood-steven/ID-Blau, commit 414a4a8) are the same network retrained by those authors;
their repository states no license for the weights. This package is a re-implementation in plain PyTorch with the same
module and weight names, so fold() only strips the "module." prefix.

Layout (the same for every method of dbis):
  net.py        Stripformer (restore()), fold()
  encoder.py    StripformerEncoder: Embeddings and Trans_block_1..12 (features at 1, 1/2, 1/4)
  blocks/       attention.py, intra_sa.py, inter_sa.py, embeddings.py; fast.py (dbisf: Stripformer(fast=True), the
                same weights on a folded, channels-last, compiled path)
"""
from .encoder import StripformerEncoder
from .net import Stripformer, fold

ENCODER = "StripformerEncoder"
ENCODER_PREFIX = ""
__all__ = ["Stripformer", "StripformerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
