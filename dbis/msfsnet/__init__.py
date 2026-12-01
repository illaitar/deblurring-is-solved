"""MSFS-Net (Qiang Li et al., multi-scale frequency separation network for image deblurring, IEEE TCSVT 2023):
dbis-MSFS-Net (plain, build_net of the authors' main.py) and dbis-MSFS-Net_TLC (MSFS-Net-Local, build_arch_net, TLC
with base size 384), each with the GoPro, RealBlur-J and RealBlur-R weights of the authors.

Architecture and weights by the authors: https://github.com/LiQiang0307/MSFS-Net (commit ebc59c79), Apache License 2.0
(LICENSE of the repository). Octave convolution from d-li14/octconv.pytorch, adaptive mixup from AECR-Net, TLC from
megvii-research (Chu et al., ECCV 2022). This package is a re-implementation in plain PyTorch.

Layout:
  net.py        MSFSNet (restore()), fold()
  encoder.py    MSFSNetEncoder: head conv, octave blocks, encoder stages, latent RCABs
  blocks/       conv.py (ResBlock, EBlock, DownBlock), octave.py (OctaveConv, OctBlock), rcab.py (RCAB, DBlock, TLC
                window mean), mix.py (adaptive mixup)
"""
from .encoder import MSFSNetEncoder
from .net import MSFSNet, fold

ENCODER = "MSFSNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["MSFSNet", "MSFSNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
