"""EVSSM (Kong et al., "Efficient Visual State Space Model for Image Deblurring", CVPR 2025) for inference:
dbis-EVSSM (GoPro), dbis-EVSSM-RealBlurJ, dbis-EVSSM-RealBlurR.

Architecture and weights by the authors: https://github.com/kkkls/EVSSM (commit 5098a5276640694a39a941119f9e8bcc3ece9fb0),
MIT License, Copyright (c) 2023 kkkls. This package is a re-implementation in plain PyTorch.

The authors call the selective-scan CUDA kernel of mamba_ssm; here it is blocks/scan.py, a chunked scan in float32
plain PyTorch (the same recurrence, different float rounding). Everything else follows models/EVSSM.py op for op,
including the transposes and flips each EVS block leaves on the map and the averaged 384/192/96 scan windows.

Layout:
  net.py        EVSSM (restore()), fold() (the authors' checkpoint, key "params" -> our state dict, same names)
  encoder.py    EVSSMEncoder: patch_embed, encoder_level1..3 (features at 1, 1/2, 1/4)
  blocks/       evs.py (EVS block: LayerNorm, SS2D, EDFFN), scan.py (selective scan), resize.py (down/upsampling)
"""
from .encoder import EVSSMEncoder
from .net import EVSSM, fold

ENCODER = "EVSSMEncoder"
ENCODER_PREFIX = ""
__all__ = ["EVSSM", "EVSSMEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
