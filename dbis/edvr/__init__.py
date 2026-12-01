"""EDVR (Wang, Chan, Yu, Dong and Loy, "EDVR: Video Restoration with Enhanced Deformable Convolutional Networks",
CVPR Workshops (NTIRE) 2019) for inference: dbis-EDVR-REDS (EDVR-L, the authors' REDS deblurring weights).

Credits and licenses
  EDVR        architecture by Xintao Wang, Kelvin C.K. Chan, Ke Yu, Chao Dong, Chen Change Loy. The code followed here is
              BasicSR v1.4.2, https://github.com/XPixelGroup/BasicSR (commit 651835a1b9d38dbbdaf45750f56906be2364f01a),
              basicsr/archs/edvr_arch.py and arch_util.py; Apache License 2.0 (LICENSE.txt of BasicSR, Copyright 2018-2022
              BasicSR Authors). The weights EDVR_L_deblur_REDS_official-ca46bd8c.pth are from the BasicSR model zoo.
This package is a re-implementation in plain PyTorch. The modulated deformable conv runs, as in the benchmark run of the
authors' code, in torchvision.ops.deform_conv2d (BasicSR's own CUDA extension is not used on either side).

Layout (the same for every method of dbis):
  net.py        the full network: EDVR (restore()), fold() (the authors' checkpoint -> the state dict)
  encoder.py    EDVREncoder: pre-deblur module, feature extraction and the three-level feature pyramid of every frame
  blocks/       resblock.py (ResidualBlockNoBN), dcn.py (DCNv2Pack), pcd.py (PCD alignment), tsa.py (TSA fusion),
                predeblur.py (pre-deblur module)
"""
from .encoder import EDVREncoder
from .net import EDVR, fold

ENCODER = "EDVREncoder"
ENCODER_PREFIX = ""
__all__ = ["EDVR", "EDVREncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
