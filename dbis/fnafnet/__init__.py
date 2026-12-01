"""F-NAFNet (Mao et al., "Intriguing Findings of Frequency Selection for Image Deblurring", AAAI 2023): dbis-FNAFNet-32
and dbis-FNAFNet-64.

Architecture and weights by the authors: https://github.com/DeepMed-Lab-ECNU/DeepRFT-AAAI2023
(commit b46a83db7126f9deaa17b8aa5c7ee93f4a368300), basicsr/models/archs/FNAFNet_arch.py (class FNAFNet, block
WNAFBlock_ffc3_gelu_sin_2block) with Options/FNAFNet{32,64}-test.yml. The network builds on NAFNet (MIT,
Copyright (c) 2022 megvii-model).

License of the authors' repository (license.md): ACADEMIC PUBLIC LICENSE. Non-commercial use only (academic
institutions for teaching and research, non-profit research organisations); modification and distribution allowed under
the same license, with the license and copyright notice and credit to the authors. Commercial use: contact the authors.
This package is a re-implementation in plain PyTorch and its weights are the authors' weights: the same non-commercial
terms apply.

Layout:
  net.py        FNAFNet (restore()), fold() (the authors' checkpoint -> our state dict; names unchanged)
  encoder.py    FNAFNetEncoder: intro, four encoder stages, middle blocks (features at 1, 1/2, 1/4, 1/8, 1/16)
  blocks/       fblock.py: the F-NAFBlock, its windowed Res-FFT branch and the authors' window split with edge windows
"""
from .encoder import FNAFNetEncoder
from .net import FNAFNet, fold

ENCODER = "FNAFNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["FNAFNet", "FNAFNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
