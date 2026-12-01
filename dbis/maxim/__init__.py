"""MAXIM (Tu, Talebi, Zhang, Yang, Milanfar, Bovik, Li, "MAXIM: Multi-Axis MLP for Image Processing", CVPR 2022)
for inference: dbis-MAXIM-3S and its REDS / RealBlur-J / RealBlur-R checkpoints.

Architecture and weights by the authors: https://github.com/google-research/maxim (commit
3c8265171ffccc80c3c9124844aef0d381609956), Apache License 2.0, Copyright 2022 Google LLC. The released checkpoints
(gs://gresearch/maxim/ckpt/Deblurring/{GoPro,REDS,RealBlur_J,RealBlur_R}/checkpoint.npz) come with the same repository.
This package is a re-implementation in plain PyTorch of the authors' JAX/Flax code (maxim/models/maxim.py), run as
their maxim/run_eval.py runs it (even + symmetric reflect pad to a multiple of 64, output of the last stage at full
scale, centre crop). Tensors stay channels-last as in flax; module and weight names are the flax names, so fold()
only re-lays the kernels out. jax.image.resize (bilinear, antialiased when shrinking; nearest) is reproduced exactly.

Layout (the same for every method of dbis):
  net.py        MAXIM (restore()), fold() (checkpoint.npz -> the state dict of MAXIM)
  encoder.py    MAXIMEncoder: stage 1 input convs, encoder blocks and bottleneck (1, 1/2, 1/4, 1/8)
  blocks/       ops.py (flax layers on NHWC, jax resize), gmlp.py (multi-axis gMLP), channel_attention.py (RCAB,
                RDCAB), cross_gating.py (CGB), unet.py (encoder / decoder / bottleneck blocks, SAM, UpSampleRatio)
"""
from .encoder import MAXIMEncoder
from .net import MAXIM, fold

ENCODER = "MAXIMEncoder"
ENCODER_PREFIX = ""
__all__ = ["MAXIM", "MAXIMEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
