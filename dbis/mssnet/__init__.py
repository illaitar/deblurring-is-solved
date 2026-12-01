"""MSSNet (Kim, Lee, Cho, "MSSNet: Multi-Scale-Stage Network for Single Image Deblurring", ECCV Workshops 2022 (AIM))
for inference: dbis-MSSNet, dbis-MSSNet-small, dbis-MSSNet-RealBlurJ, dbis-MSSNet-RealBlurR.

Architecture and weights by the authors: https://github.com/kky7/MSSNet (commit c5cc0c0b03c6d693a7b3d50d5ee42743aeb3c4e0).
The repository states NO LICENSE (no LICENSE file, none in the README); its code is based on MPRNet (MIT). Treat the
weights and architecture as all rights reserved by the authors until they state otherwise.
This package is a re-implementation in plain PyTorch of model/MSSNet_eval.py (DeblurNet). The authors' conv-based
PixelUnshuffle is F.pixel_unshuffle (same channel order, exact); the five training-only tails are not built.

Layout:
  net.py        MSSNet (restore()), fold()
  encoder.py    MSSNetEncoder: scales 1, 2 and scale 3 up to the last encoder E3_3 (features at 1, 1/2, 1/4)
  blocks/       resblock.py, resample.py, unet.py (the U-Net Encoder/Decoder of a stage)
"""
from .encoder import MSSNetEncoder
from .net import MSSNet, fold

ENCODER = "MSSNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MSSNet", "MSSNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
