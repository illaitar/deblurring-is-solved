"""FSNet (Cui, Ren, Cao, Knoll, "Image Restoration via Frequency Selection", IEEE TPAMI 2024) for inference: dbis-FSNet.

Architecture and weights by the authors: https://github.com/c-yn/FSNet (commit 07962e1c7929106b3e6b25be87c67e0a6e0c86cf),
MIT License, Copyright (c) 2023 Yuning Cui. This package is a re-implementation in plain PyTorch (no einops).

dbis-FSNet gives the outputs of the authors' Motion_deblurring/models/FSNet.py (FSNet(num_res=16), gopro.pkl, output [2],
reflect pad to a multiple of 8, eval.py). The local means AvgPool2d(base_size=80) take a kernel of feature size * 80 / 256,
recomputed for every input shape.

dbisf-FSNet (FSNet(fast=True)): the same weights run by blocks/fast.py (local means as band-matrix products, the
dynamic filter as a depthwise conv, no coarse outputs), float16, compiled with max-autotune and CUDA graphs, weights
stored qc48 (13.2 MB). On the 8 test sets of the leaderboard row within -0.010 dB of the authors (worst: DVD).

Layout: net.py (FSNet, fold), encoder.py (FSNetEncoder: SCM/FAM, feat_extract, the three encoder stages),
blocks/ (layers.py, frequency.py, resblock.py, heads.py).
"""
from .encoder import FSNetEncoder
from .net import FSNet, fold

ENCODER = "FSNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["FSNet", "FSNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
