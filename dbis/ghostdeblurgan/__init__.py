"""Ghost-DeblurGAN (Liu et al., "Application of Ghost-DeblurGAN to Fiducial Marker Detection", IROS 2022) for
inference: dbis-Ghost-DeblurGAN.

Architecture and weights by the authors: https://github.com/York-SDCNLab/Ghost-DeblurGAN (commit b135613a), MIT License,
Copyright (c) 2021 York-SDCNLab. The GhostNet backbone follows timm 0.4.12 (Apache-2.0, Ross Wightman), itself after
huawei-noah/CV-backbones. This package is a re-implementation in plain PyTorch.

dbis-Ghost-DeblurGAN gives the outputs of the authors' FPNGhostNet(norm_layer=HINet) with trained_weights/
fpn_ghostnet_gm_hin.h5 (GoPro), run as the benchmark runs it: whole frame, replicate pad to 32, [-1, 1], and every
BatchNorm on the statistics of the input frame (the authors' test_metrics.py runs the generator in train mode).

Layout:
  net.py        GhostDeblurGAN (heads, smooth, final; restore()), fold()
  encoder.py    GhostDeblurGANEncoder: GhostNet backbone + FPN top-down path (features at 1/2 ... 1/32)
  blocks/       ghostnet.py (GhostNet blocks), fpn_parts.py (HIN norm, norm-free GhostModule, FPN head)
"""
from .encoder import GhostDeblurGANEncoder
from .net import GhostDeblurGAN, fold

ENCODER = "GhostDeblurGANEncoder"
ENCODER_PREFIX = ""
__all__ = ["GhostDeblurGAN", "GhostDeblurGANEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
