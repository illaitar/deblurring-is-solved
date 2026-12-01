"""HINet (Chen et al., "HINet: Half Instance Normalization Network for Image Restoration", CVPR Workshops 2021):
dbis-HINet (GoPro) and dbis-HINet-REDSjpeg (REDS, JPEG-compressed blur).

Architecture and weights by the authors: https://github.com/megvii-model/HINet (commit
4e7231543090e6280d03fac22b3bb6869a25dfad), MIT License, Copyright (c) 2021 megvii-model.
This package is a re-implementation in plain PyTorch of basicsr/models/archs/hinet_arch.py (HINet(wf=64,
hin_position_left=3, hin_position_right=4)); the weight names are the authors', fold() leaves them unchanged.

Layout:
  net.py        HINet (restore()), fold()
  encoder.py    HINetEncoder: conv_01 and the stage-1 down path (features at 1, 1/2, 1/4, 1/8, 1/16)
  blocks/       unet.py (UNetConvBlock with HIN and CSFF, UNetUpBlock), sam.py (Supervised Attention Module)
Preset: the whole frame, replicate-padded to a multiple of 16, fp32 (the authors' test yml crops 256 grids; the
benchmark runs whole frames).
"""
from .encoder import HINetEncoder
from .net import HINet, fold

ENCODER = "HINetEncoder"
ENCODER_PREFIX = ""
__all__ = ["HINet", "HINetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
