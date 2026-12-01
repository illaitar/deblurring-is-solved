"""DeblurGAN-v2 (Kupyn, Martyniuk, Wu, Wang, "DeblurGAN-v2: Deblurring (Orders-of-Magnitude) Faster and Better",
ICCV 2019) for inference: dbis-DeblurGANv2-Inception, dbis-DeblurGANv2-MobileNet, dbis-DeblurGANv2-MobileNet_bnfix.

Architecture and weights by the authors: https://github.com/VITA-Group/DeblurGANv2 (commit
c16bd9f5be63885389a57202c74023531d9ca086), BSD 3-Clause License, Copyright (c) 2019, Orest Kupyn, Tetiana Martyniuk,
Junru Wu and Zhangyang Wang. The Inception-ResNet-v2 backbone follows pretrainedmodels (Cadene,
https://github.com/Cadene/pretrained-models.pytorch, BSD 3-Clause). This package is a re-implementation in plain PyTorch.

The released generators (trained on GoPro + DVD + NFS) are run as the authors run them, in train mode: every norm
(InstanceNorm of the FPN, BatchNorm of the backbone) uses the statistics of the current frame (bn_batch_stats=True).
dbis-DeblurGANv2-MobileNet (bn_batch_stats=False) reproduces the off-protocol leaderboard row that kept the
MobileNetV2 BatchNorms on running statistics.

Layout:
  net.py        DeblurGANv2 (FPN heads, smoothing, tanh residual; restore()), fold()
  encoder.py    DeblurGANv2Encoder: backbone + FPN top-down path (maps at 1/2 ... 1/32)
  blocks/       norm.py, inception.py, mobilenet.py, fpn_head.py
"""
from .encoder import DeblurGANv2Encoder
from .net import DeblurGANv2, fold

ENCODER = "DeblurGANv2Encoder"
ENCODER_PREFIX = ""
__all__ = ["DeblurGANv2", "DeblurGANv2Encoder", "fold", "ENCODER", "ENCODER_PREFIX"]
