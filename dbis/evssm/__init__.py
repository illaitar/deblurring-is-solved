"""EVSSM (Kong et al., "Efficient Visual State Space Model for Image Deblurring", CVPR 2025) for inference:
dbis-EVSSM (GoPro), dbis-EVSSM-RealBlurJ, dbis-EVSSM-RealBlurR, dbis-EVSSM-UniMotionDeblur.

Architecture and weights by the authors: https://github.com/kkkls/EVSSM (commit 5098a5276640694a39a941119f9e8bcc3ece9fb0),
MIT License, Copyright (c) 2023 kkkls. This package is a re-implementation in plain PyTorch.

dbis-EVSSM-UniMotionDeblur: the EVSSM checkpoint of the UniMotionDeblur release (Mao et al., "DeepRFTv3: Deep Residual
Fourier Convolution for Unified Image Deblurring", arXiv 2610.12941; weights https://huggingface.co/XintianMao1997/
UniMotionDeblur, ckpts/EVSSM/uniMotionDeblur.pth, key params_ema, Apache-2.0), trained on GoPro, HIDE, REDS, RSBlur,
LOLBlur, RealBlur-J and RealBlur-R. Its network is basicsr/archs/EVSSM_arch.py of https://github.com/INVOKERer/DeepRFTv3
(commit 65cbda27500ebcb5349dd61e84a13be91cff0a49): the same layers and weight names, but SS2D runs its projections on
the whole map and only the selective scan in 256 / 128 / 64 windows (EVSSM(patch=256, windows="scan"),
blocks/windows.py), and the release is tested in float32.

The authors call the selective-scan CUDA kernel of mamba_ssm; here it is blocks/scan.py, a chunked scan in float32
plain PyTorch (the same recurrence, different float rounding). Everything else follows models/EVSSM.py op for op,
including the transposes and flips each EVS block leaves on the map and the averaged 384/192/96 scan windows.

Layout:
  net.py        EVSSM (restore()), fold() (the authors' checkpoint, key "params" -> our state dict, same names)
  encoder.py    EVSSMEncoder: patch_embed, encoder_level1..3 (features at 1, 1/2, 1/4)
  blocks/       evs.py (EVS block: LayerNorm, SS2D, EDFFN), scan.py (selective scan), resize.py (down/upsampling),
                windows.py (the scan windows of the UniMotionDeblur release)
"""
from .encoder import EVSSMEncoder
from .net import EVSSM, fold

ENCODER = "EVSSMEncoder"
ENCODER_PREFIX = ""
__all__ = ["EVSSM", "EVSSMEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
