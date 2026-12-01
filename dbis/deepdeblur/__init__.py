"""DeepDeblur (Nah, Kim, Lee, "Deep Multi-scale Convolutional Neural Network for Dynamic Scene Deblurring", CVPR 2017)
for inference: dbis-DeepDeblur (GoPro), dbis-DeepDeblur-REDS, dbis-DeepDeblur-GoProREDS, and the fast versions
dbisf-DeepDeblur, dbisf-DeepDeblur-GoProREDS (DeepDeblur(fast=True): same state dict, blocks/fast.py).

Architecture and weights: the authors' PyTorch re-implementation https://github.com/SeungjunNah/DeepDeblur-PyTorch
(commit e92dc7c3337127887da617ffe819b49cb022fd81), MIT License, Copyright (c) 2018 Seungjun Nah.
This package is a re-implementation in plain PyTorch (src/model/MSResNet.py, ResNet.py, common.py) with the demo's
input pyramid (skimage.transform.pyramid_gaussian) written in torch.

Layout:
  net.py        DeepDeblur (restore()), fold() (identity: the authors' weight names are kept)
  encoder.py    DeepDeblurEncoder: the three scale ResNets and the up paths; trunk features at 1, 1/2, 1/4
  blocks/       resblock.py (ResBlock), resnet.py (one scale, conv_end up path), pyramid.py (Gaussian pyramid),
                fast.py (the dbisf inference path: float16 channels_last, cuDNN fused conv + bias + ReLU)
"""
from .encoder import DeepDeblurEncoder
from .net import DeepDeblur, fold

ENCODER = "DeepDeblurEncoder"
ENCODER_PREFIX = ""
__all__ = ["DeepDeblur", "DeepDeblurEncoder", "ENCODER", "ENCODER_PREFIX", "fold"]
