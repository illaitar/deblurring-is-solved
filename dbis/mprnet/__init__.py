"""MPRNet (Zamir, Arora, Khan, Hayat, Khan, Yang, Shao, "Multi-Stage Progressive Image Restoration", CVPR 2021) for
inference: dbis-MPRNet (the deblurring release, trained on GoPro).

Architecture and weights by the authors: https://github.com/swz30/MPRNet, commit
43feb2aed45f5e0b9082c78c8c455160e30a3a82. License as the repository states it (LICENSE.md): ACADEMIC PUBLIC LICENSE,
NON-COMMERCIAL use only ("MPRNet is free for use in noncommercial settings"); copies, modified or not, must be
distributed under the same license with the authors' credit. Commercial use: contact the authors. This package is a
re-implementation in plain PyTorch with the authors' module and weight names (fold() only renames) and is under the
same license.

Layout:
  net.py        MPRNet (restore(); stages() = the authors' three outputs), fold()
  encoder.py    MPRNetEncoder: shared PReLU, shallow_feat1, stage1_encoder (features at 1, 1/2, 1/4)
  blocks/       cab.py (CAB, CALayer), resample.py, unet.py (Encoder, Decoder), sam.py (SAM), orsnet.py (ORB, ORSNet)
"""
from .encoder import MPRNetEncoder
from .net import MPRNet, fold

ENCODER = "MPRNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MPRNet", "MPRNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
