"""SIUN (Ye, Lyu, Chen, "Scale-Iterative Upscaling Network for Image Deblurring", IEEE Access 2020): dbis-SIUN.

Architecture and weights by the authors: https://github.com/minyuanye/SIUN (commit
d62bc50915d054a807aa0aac858de95497d6e382), Keras / TensorFlow, weights code/model/generator.h5 in the repository.
LICENSE: the repository states no license (no LICENSE file, none in the README). All rights stay with the authors;
use beyond research reproduction needs their permission. This package is a re-implementation in plain PyTorch.

dbis-SIUN gives the outputs of the benchmark adapter (eval/adapters/nb_classic.py b_siun), a PyTorch port of the Keras
graph checked equal to it (2e-6): TF 'same' padding, Conv2DTranspose cropping and depth_to_space as TensorFlow, the
skimage Gaussian pyramid of the authors' application (4 scale iterations, the config default).

Layout:
  net.py        SIUN (restore()), fold() (Keras weights -> state dict), read_h5() (generator.h5 -> Keras weight dict)
  encoder.py    SIUNEncoder: conv1 and the encoder half of the first U-Net of the scale step
  blocks/       tfops.py (TF conv / deconv / depth_to_space, Gaussian pyramid), resblock.py (ResBlock, RDB)
Weight names are the Keras auto names (convs.conv2d_1 ... conv2d_99, deconvs.conv2d_transpose_1 ... 4).
"""
from .encoder import SIUNEncoder
from .net import SIUN, fold, read_h5

ENCODER = "SIUNEncoder"
ENCODER_PREFIX = ""
__all__ = ["SIUN", "SIUNEncoder", "fold", "read_h5", "ENCODER", "ENCODER_PREFIX"]
