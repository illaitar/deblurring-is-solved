"""PSS-NSC (Gao, Tao, Shen, Jia, "Dynamic Scene Deblurring with Parameter Selective Sharing and Nested Skip
Connections", CVPR 2019) for inference: dbis-PSS-NSC.

Architecture and weights by the authors: https://github.com/firenxygao/deblur, commit
5791a82cc9b84e7401441e90cc9ceefeca24f742. The repository states NO license (no LICENSE file, nothing in the README):
all rights stay with the authors; use of the code and weights beyond research needs their permission.
The original is TensorFlow 1.7; this package is a re-implementation in plain PyTorch (TF 'SAME' padding and the TF 1.x
legacy bilinear resize reproduced). Weights: checkpoints/default (trained on GoPro), dumped from TF to npz.

Layout:
  net.py        PSSNSC (restore()), fold() (TF variables -> our state dict)
  encoder.py    PSSNSCEncoder: shared dense blocks + per-level layers; forward gives the finest level's encoder features
  blocks/       dense.py (ResBlock, DenseBlock), tfops.py (TF padding, TF bilinear resize, conv),
                fast.py + triton_conv.py (dbisf-PSS-NSC: PSSNSC(fast=True), the fast inference path)
"""
from .encoder import PSSNSCEncoder
from .net import PSSNSC, fold

ENCODER = "PSSNSCEncoder"
ENCODER_PREFIX = ""
__all__ = ["PSSNSC", "PSSNSCEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
