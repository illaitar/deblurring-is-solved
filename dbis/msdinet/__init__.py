"""MSDI-Net (Li et al., "Learning Degradation Representations for Image Deblurring", ECCV 2022) for inference:
dbis-MSDI-Net (whole frame) and dbis-MSDI-Nettiled (the authors' 256 grids), and their fast versions dbisf-MSDI-Net and
dbisf-MSDI-Nettiled (MSDINet(fast=True), blocks/fast.py: float16 except the degradation encoder, merged SPADE convs).

Architecture and weights by the authors: https://github.com/dasongli1/Learning_degradation, commit
9ba7c63a9a54d24463bc19ca2c480cd9fa834d0c. The repository has NO license file and states no license. Its degradation
encoder and injection blocks (encoder1.py, architecture1.py, normalization1.py) carry the NVIDIA SPADE header:
"Copyright (C) 2019 NVIDIA Corporation. Licensed under the CC BY-NC-SA 4.0 license" (non-commercial, share-alike).
The U-Net follows HINet / BasicSR. This package is a re-implementation in plain PyTorch.

fold() evaluates the spectral norms once (weight_orig / sigma, as torch does in eval mode) and drops the checkpoint
keys of layers absent from the released code.

Layout:
  net.py        MSDINet (restore()), fold()
  encoder.py    MSDINetEncoder: degradation encoder + prior upsampling and the stage-1 down path
  blocks/       unet.py (UNetConvBlock, UNetUpBlock, SAM), spade.py (SPADE1, SPADEResnetBlock1),
                prior.py (ConvEncoder, PriorUpsampling), fast.py (the dbisf inference path)
"""
from .encoder import MSDINetEncoder
from .net import MSDINet, fold

ENCODER = "MSDINetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MSDINet", "MSDINetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
