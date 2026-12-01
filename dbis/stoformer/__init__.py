"""Stoformer (Xiao et al., "Stochastic Window Transformer for Image Restoration", NeurIPS 2022) for inference:
dbis-Stoformer (whole frame) and dbis-Stoformertiled (the authors' 512 px split, overlap 32).

Architecture and weights by the authors: https://github.com/jiexiaou/Stoformer (commit 466391c159bb06a32e2c8d7c094a8e89aad91fac).
LICENSE: the repository states no license (no LICENSE file, none in the README); all rights stay with the authors.
This package is a re-implementation in plain PyTorch (no timm, no einops).

Differences from the authors' stoformer.py: H and W of every token map are passed explicitly (the authors' code takes
H = W = sqrt(L), i.e. square inputs only; for square inputs both are the same), and the eval-mode expectation buffer is
created on the input's device instead of with .cuda(). At test time each block averages its window attention over
all 64 shifts of the 8 x 8 window grid (running mean, the authors' order of operations).

dbisf-Stoformer / dbisf-Stoformertiled (Stoformer(fast=True)): the same network and the same function. The mean over
the 64 shifts is computed in one pass (blocks/fastattn.py explains the algebra): for each query, one exponential per
neighbour of its 15 x 15 neighbourhood, the 64 window sums as 8 x 8 box sums and each key's weight as the box sum of
1 / Z over the windows that hold it, then one product with the values. blocks/fasttri.py is that pass as one Triton
kernel (CUDA); the 1/16 bottleneck, whose scores spread too far for one exponential reference in float32, takes a
softmax per window (fastattn's exact path). In float32 the outputs stay within 1e-6 of dbis. The dbisf tiled row runs
all 6 tiles of a 720p frame in one call. Weights: dbisf-Stoformer.wpk (qc32, both rows).

Layout:
  net.py        Stoformer (restore()), fold() (the authors' checkpoint -> our state dict; same names)
  encoder.py    StoformerEncoder: input projection, encoderlayer_0..3, dowsample_0..3 and the bottleneck "conv"
  blocks/       stoblock.py (StoTransformerBlock, LeFF, BasicStoformerLayer), sampling.py (projections, down/up),
                fastattn.py + fasttri.py (dbisf: the shift mean in one pass, PyTorch and Triton)
"""
from .encoder import StoformerEncoder
from .net import Stoformer, fold

ENCODER = "StoformerEncoder"
ENCODER_PREFIX = ""
__all__ = ["Stoformer", "StoformerEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
