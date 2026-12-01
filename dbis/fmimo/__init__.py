"""FMIMO-UNet (Mao et al., "Intriguing Findings of Frequency Selection for Image Deblurring", AAAI 2023; the DeepRFT
journal / AAAI code base) for inference: dbis-F-MIMO-S, dbis-F-MIMO, dbis-F-MIMOPlus and their _tiled / RealBlur rows.

Architecture and weights by the authors: https://github.com/DeepMed-Lab-ECNU/DeepRFT-AAAI2023
(commit b46a83db7126f9deaa17b8aa5c7ee93f4a368300). License as the repository states it (license.md): "ACADEMIC PUBLIC
LICENSE" -- non-commercial use, modification and distribution allowed with the license and copyright notice and under
the same license; COMMERCIAL USE IS NOT ALLOWED. "DeepRFT is free for use in noncommercial settings: at academic
institutions for teaching and research use, and at non-profit research organizations." This package is a
re-implementation in plain PyTorch (no einops, no basicsr) and inherits that non-commercial license.

Layout (the same for every method of dbis):
  net.py        FMIMOUNet (restore()), fold() (identity apart from "module." prefixes)
  encoder.py    FMIMOUNetEncoder: feat_extract 0-2, SCM / FAM and the three encoder stages (1, 1/2, 1/4)
  blocks/       layers.py: BasicConv, Res-FFT-ReLU block, AFF, SCM, FAM; grids.py: the authors' 256/32 test tiling
"""
from .encoder import FMIMOUNetEncoder
from .net import FMIMOUNet, fold

ENCODER = "FMIMOUNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["FMIMOUNet", "FMIMOUNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
