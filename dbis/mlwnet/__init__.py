"""MLWNet (Gao, Qiu et al., "Efficient Multi-Scale Network with Learnable Discrete Wavelet Transform for Blind Motion
Deblurring", CVPR 2024) for inference: dbis-MLWNet-B (plain) and dbis-MLWNet-B_TLC (the authors' MLWNet_Local,
base_size 384), with the GoPro, RealBlur-J and RealBlur-R checkpoints of width 64.

Architecture and weights by the authors: https://github.com/thqiu0419/MLWNet (commit 523d164b21b88004962a770c11da9b59da996638),
MIT License, Copyright (c) 2022 megvii-model (the LICENSE file of the repository, inherited from NAFNet; the wavelet
block is modified from ptwt, as its header says). This package is a re-implementation in plain PyTorch (no pywt,
einops, basicsr); weights keep the authors' names.

Layout:
  net.py        MLWNet (restore()), Fusion, Decoder, fold()
  encoder.py    MLWNetEncoder (the authors' Encoder under `encoder.`: NAFBlocks at 1/1..1/8)
  blocks/       common.py (LayerNorm2d, global / TLC pool), nafblock.py, wavelet.py (LWN, WaveletBlock),
                fast.py (the dbisf inference path: MLWNet(fast=True), dbisf-MLWNet-B and dbisf-MLWNet-BTLC)
"""
from .encoder import MLWNetEncoder
from .net import MLWNet, fold

ENCODER = "MLWNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MLWNet", "MLWNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
