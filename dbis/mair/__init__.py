"""MaIR (Li et al., "MaIR: A Locality- and Continuity-Preserving Mamba for Image Restoration", CVPR 2025) for
inference: dbis-MaIR (MaIRUNet, motion deblurring checkpoint MaIR_MotionDeblur.pth) and dbisf-MaIR (MaIR(fast=True):
the four-way NSS selective scan with its gather / scatter as one Triton op, the gating's weighted sum + out_norm + silu
gate as a second one, float16 autocast with the scan in float32; weights rounded per output channel to std/128, qc128).

Architecture and weights by the authors: https://github.com/XLearning-SCU/2025-CVPR-MaIR, commit
07d58af10175f52bba0bb6f82edba1ea5d891e12. The repository states no license (no LICENSE file, none in the README):
all rights stay with the authors; use of the weights and code is not licensed for any purpose by the repository.
This package is a re-implementation in plain PyTorch.

The selective scan of mamba_ssm (a CUDA kernel) is replaced by a two-level chunked scan in PyTorch (blocks/scan.py, the
same as dbis/eamamba): the same recurrence in float32, different rounding order. The NSS scan ids are built as the
authors' shift_scanf_util (shift_len 0; the shifted ids are never used by the released network) with one reshape in
place of their per-row loop.

Layout:
  net.py        MaIR (restore()), fold() (checkpoint "params" -> our state dict, same names)
  encoder.py    MaIREncoder: patch_embed, encoder levels 1-3, downsamplings, latent (1, 1/2, 1/4, 1/8)
  blocks/       vssblock.py (VSSBlock, LoSh2D, ShuffleAttn, Mlp, resizing), nss.py (scan orders), scan.py,
                fast.py (dbisf: Triton NSS scan op and fused gate norm; needs triton)
"""
from .encoder import MaIREncoder
from .net import MaIR, fold

ENCODER = "MaIREncoder"
ENCODER_PREFIX = ""
__all__ = ["MaIR", "MaIREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
