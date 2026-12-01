"""VDTR (Cao, Fan, Zhang, Wang, Yang, "VDTR: Video Deblurring with Transformer", IEEE TCSVT 2022) for inference:
dbis-VDTR (GoPro), dbis-VDTR-BSD2 (BSD 2ms-16ms), dbis-VDTR-DVD, and dbisf-VDTR (GoPro: VDTR(fast=True), the same
network run faster, weights rounded per output channel, see net.py and blocks/fast.py).

Credits and licenses
  VDTR   https://github.com/ljzycmd/VDTR (commit d37d41e), by Mingdeng Cao et al.; MIT License, Copyright (c) 2024
         Mingdeng (LICENSE of the repository). Architecture, test procedure (SimDeblur, 5-frame window) and weights are
         theirs.
This package is a re-implementation in plain PyTorch: the einops rearranges are view / permute, nn.MultiheadAttention
is kept (the same weight names), everything else is the authors' maths in the same order.

Layout:
  net.py        VDTR (temporal fusion, reconstructor, upsampling; restore()), fold()
  encoder.py    VDTREncoder: patch embedding + per-frame transformer U-Net (features at 1/4)
  blocks/       local_transformer.py (windowed attention, FFN, space/depth convs), temporal_transformer.py (temporal
                fusion), trans_unet.py (the U-Net); dbisf: fast.py (channels-last forward, folded last layers,
                per-frame encoder / window decoder) and wattn.py (Triton kernels for the windowed attention)
"""
from .encoder import VDTREncoder
from .net import VDTR, fold

ENCODER = "VDTREncoder"
ENCODER_PREFIX = ""
__all__ = ["VDTR", "VDTREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
