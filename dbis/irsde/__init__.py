"""IR-SDE (Luo et al., "Image Restoration with Mean-Reverting Stochastic Differential Equations", ICML 2023) for
inference: dbis-IR-SDE.

Architecture, sampler and weights by the authors: https://github.com/Algolzw/image-restoration-sde (commit
2598d73cde3a1e2cf78c4ba4923414e1f4b90393), MIT License, Copyright (c) 2023 Ziwei Luo. This package is a
re-implementation in plain PyTorch (no einops).

dbis-IR-SDE is the deblurring release (ir-sde-deblurring.pth, trained by the authors on GoPro): a ConditionalUNet
(nf 64, depth 4, 137.1 M parameters) as the noise/score network of a mean-reverting SDE (max_sigma 10, T 100, cosine
schedule, eps 0.005). restore() runs the benchmark's preset: whole frame, fp32, and per frame a fixed seed 0
(torch.manual_seed in a forked RNG) for the start noise and the 100 reverse-SDE steps. The output is stochastic in
the seed; with the same seed, device and torch build it reproduces the authors' sampler.

dbisf-IR-SDE (IRSDE(fast=True), blocks/fast.py) is the fast version: the same weights (stored as float16), sampler and
random numbers; float16 convolutions with LayerNorm, the linear attention's softmaxes and context and the SDE update in
float32, t tables for the time MLPs, one compiled function per reverse-SDE step.

Layout (the same for every method of dbis):
  net.py        IRSDE (score U-Net + sampler, restore()), fold()
  encoder.py    IRSDEEncoder: init conv, time MLP and the down path of the U-Net
  blocks/       resblock.py, attention.py, embedding.py, sde.py
"""
from .encoder import IRSDEEncoder
from .net import IRSDE, fold

ENCODER = "IRSDEEncoder"
ENCODER_PREFIX = ""
__all__ = ["IRSDE", "IRSDEEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
