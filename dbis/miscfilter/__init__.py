"""MISCFilter (Liu et al., "Motion-adaptive Separable Collaborative Filters for Blind Motion Deblurring", CVPR 2024)
for inference: dbis-MISCFilter (GoPro), dbis-MISCFilter-RealBlurJ, dbis-MISCFilter-RealBlurR and the same weights with
the authors' 256 px windows (dbis-MISCFiltertiled*).

Architecture and weights by the authors: https://github.com/ChengxuLiu/MISCFilter (commit aca59a8), MIT License,
Copyright (c) 2024 Chengxu Liu. This package is a re-implementation in plain PyTorch.

Differences from the authors' code, none of which changes the outputs beyond float rounding:
  * DO-Conv (W, D, D_diag) is folded by fold() into the plain conv weight it computes at every forward.
  * The CuPy kernel MISCKernel_cuda.py is the PyTorch port of the benchmark (same index arithmetic).
  * irfft2 of the frequency branch drops the imaginary parts of the DC / Nyquist columns before the C2R, as the CPU
    library does (cuFFT's result for that non-Hermitian input is undefined; see blocks/fft_resblock.py).

Layout:
  net.py        MISCFilter (restore()), fold(), the authors' window partition
  encoder.py    MISCFilterEncoder: SCM / FAM inputs, feat_extract, the three encoder stages (1, 1/2, 1/4)
  blocks/       conv.py (BasicConv), fft_resblock.py (ResBlock + irfft2), stages.py (EBlock, AFF, SCM, FAM,
                flow_warp), misc_kernel.py (the motion-adaptive kernel)
"""
from .encoder import MISCFilterEncoder
from .net import MISCFilter, fold

ENCODER = "MISCFilterEncoder"
ENCODER_PREFIX = ""
__all__ = ["MISCFilter", "MISCFilterEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
