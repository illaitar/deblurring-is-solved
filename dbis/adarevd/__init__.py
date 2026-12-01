"""AdaRevD / RevD (Mao et al., "AdaRevD: Adaptive Patch Exiting Reversible Decoder Pushes the Limit of Image
Deblurring", CVPR 2024) for inference: dbis-AdaRevD-B, dbis-AdaRevD-Btiled, dbis-RevD-S.

Architecture and weights by the authors: https://github.com/INVOKERer/AdaRevD (commit 33fb62d20d52b994aa2efacfe8f9c65250a38995).
License as the repository states it (LICENSE.md): "ACADEMIC PUBLIC LICENSE": non-commercial use only (teaching and
research at academic institutions and non-profit organisations), modification and distribution allowed under the same
license with the license and copyright notice kept; commercial use needs the authors' permission. NOT for commercial use.
The encoder is UFPNet (Fang et al., CVPR 2023, built on NAFNet, MIT, Copyright (c) 2022 megvii-model) with the FKP
kernel prior (Liang et al., CVPR 2021). This package is a re-implementation in plain PyTorch, same weight names.

Notes:
  * the UFPNet encoder perturbs its kernel code with torch.randn_like (as the authors' test): outputs depend on torch's
    global RNG; seed it (torch.manual_seed) before a call for repeatable results.
  * AdaRevD-B: adaptive exit chosen per patch by a classifier (classifier.zip GoPro.pth, the "ape" module), exit_idx
    (4, 4, 3, 3, 2, 1). Variant "whole": one patch = the whole frame, plain UFPNet encoder; "tiled" (authors' val.py):
    TLC encoder on the whole frame, decoders on 384 px feature patches with overlap 32, per-patch exits.
  * RevD-S: two sub-decoders, all run (pretrain mode), output of the second; whole frame.

Layout:
  net.py        AdaRevD (restore()), fold() (checkpoint params [+ classifier] -> state dict)
  encoder.py    AdaRevDEncoder: UFPNet encoder + conv_features (five features 1/1 ... 1/16)
  blocks/       norm.py, nafblock.py (NAFBlock, NAFBlockKernel, TLC WindowMean), kernel_prior.py (kernel code + FKP flow),
                fcnaf.py (FCNAFBlock), decoder.py (UniDecoder, Classifier)
"""
from .encoder import AdaRevDEncoder
from .net import AdaRevD, fold

ENCODER = "AdaRevDEncoder"
ENCODER_PREFIX = ""
__all__ = ["AdaRevD", "AdaRevDEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
