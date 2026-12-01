"""DBGAN (Zhang et al., "Deblurring by Realistic Blurring", CVPR 2020 oral) for inference: dbis-DBGAN.

Architecture and weights by the authors: https://github.com/HDCVLab/Deblurring-by-Realistic-Blurring
(commit 8f6944f68093a4d436e9e7f588e84fffdb2ff11a). The repository states NO license (no LICENSE file, nothing in the
README): all rights reserved by the authors; use of the weights for anything beyond research evaluation is unclear.
The generator is ESRGAN's RRDBNet (code derived from BasicSR/ESRGAN by Xintao Wang et al., Apache-2.0 upstream).
Weights: makeblur_test_code.zip -> experiments/G.pth (Google Drive 1uifaovTlmFExO9d2rOmcr5w7uUSLjHWK); the release does
not say whether it is the paper's DBGAN or DBGAN(+) row. This package is a re-implementation in plain PyTorch.

Layout:
  net.py        DBGAN (restore()), fold() (identity renaming: the authors' names are kept)
  encoder.py    DBGANEncoder: first conv + RRDB trunk (full-resolution features, 64 channels)
  blocks/       rrdb.py: ResidualDenseBlock, RRDB, Trunk
"""
from .encoder import DBGANEncoder
from .net import DBGAN, fold

ENCODER = "DBGANEncoder"
ENCODER_PREFIX = ""
__all__ = ["DBGAN", "DBGANEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
