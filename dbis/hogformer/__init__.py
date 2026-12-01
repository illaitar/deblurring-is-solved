"""HOGformer (Wu et al., 2025, all-in-one image restoration with histogram-of-oriented-gradients guided attention)
for inference: dbis-HOGformer.

Architecture and weights by the authors: https://github.com/Fire-friend/HOGformer (commit
82961767c00140a96698ad24b6c75ba5de69a71e), MIT License, Copyright (c) 2025 Jiawei Wu. This package is a
re-implementation in plain PyTorch of settingIII&IV/net/model.py (einops replaced by view/permute, same order of
operations), loading the five-task all-in-one checkpoint (README "Five Tasks", file adair5d.ckpt; trained on a mix of
denoising, deraining, dehazing, GoPro deblurring and low-light data).

Layout:
  net.py        HOGformer (restore()), fold() (Lightning checkpoint -> our state dict: strip "net.", drop cri_HOGloss)
  encoder.py    HOGformerEncoder: patch embedding, encoder levels 1-3 with input skips, latent (1, 1/2, 1/4, 1/8)
  blocks/       attention.py (DHOGSA), transformer.py (norm, FFN_DIFF, TransformerBlock), sampling.py
"""
from .encoder import HOGformerEncoder
from .net import HOGformer, fold

ENCODER = "HOGformerEncoder"
ENCODER_PREFIX = ""
__all__ = ["HOGformer", "HOGformerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
