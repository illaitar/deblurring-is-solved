"""BioIR (Cui et al., "Bio-inspired image restoration", NeurIPS 2025) for inference: dbis-BioIR.

Architecture and weights by the authors: https://github.com/c-yn/BioIR (commit ff61e477ecf64db2731ef080a1e586f3f9d4248d),
MIT License, Copyright (c) 2025 Yuning Cui. This package is a re-implementation in plain PyTorch of
All_in_One/net/model.py (no einops). Checkpoint: BioIR5D.ckpt of the All_in_One five-degradation release (one blind
model for denoising, deraining, dehazing, deblurring (GoPro) and low-light), weights unchanged.

dbis-BioIR-UniMotionDeblur: BioIR trained on the unified UniMotionDeblur set (GoPro, HIDE, REDS, RSBlur, LOLBlur,
RealBlur-J, RealBlur-R) by Mao et al., "DeepRFTv3: Deep Residual Fourier Convolution for Unified Image Deblurring"
(arXiv 2610.12941). Weights: https://huggingface.co/XintianMao1997/UniMotionDeblur (revision
b45deabc5c3494cf7ee33b0d2abc71a819831797, ckpts/BioIR/uniMotionDeblur.pth, key params_ema), Apache-2.0 as the model
card states. Code: https://github.com/INVOKERer/DeepRFTv3 (commit 65cbda27500ebcb5349dd61e84a13be91cff0a49,
basicsr/archs/BioIR_arch.py, the authors' model.py without reduce_chan_level2; no license stated in that repository).
BioIR(reduce_chan=False, mult=8, precision="fp32"): the fork's layout and its benchmark adapter's preset.

Layout (the same for every method of dbis):
  net.py        the full network: BioIR (restore()), fold() (the authors' checkpoint -> the state dict of BioIR)
  encoder.py    BioIREncoder: patch embedding and the three encoder levels (features at 1, 1/2, 1/4)
  blocks/       attblock.py: AttBlock (LayerNorm, AttModule with L2H / H2L, gated FFN); resize.py: Down/Upsample, Fuse
"""
from .encoder import BioIREncoder
from .net import BioIR, fold

ENCODER = "BioIREncoder"
ENCODER_PREFIX = ""
__all__ = ["BioIR", "BioIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
