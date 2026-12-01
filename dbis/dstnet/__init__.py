"""DSTNet (Pan, Xu, Dong, Ge and Tang, "Deep Discriminative Spatial and Temporal Network for Efficient Video
Deblurring", CVPR 2023) for inference: dbis-DSTNet (GoPro), dbis-DSTNet-BSD1, dbis-DSTNet-DVD, and dbisf-DSTNet (GoPro;
the dbisf options of net.py, all off for the dbis models).

Credits and licenses
  DSTNet      https://github.com/xuboming8/DSTNet (commit d42c1e3), by Jinshan Pan, Boming Xu, Jiangxin Dong, Jianjun Ge,
              Jinhui Tang; MIT License, Copyright (c) 2023 hippopmonkey (LICENSE of the repository, a BasicSR fork).
              Architecture, inference procedure and the weights (GOPRO.pth, BSD.pth, DVD.pth) are theirs.
  The pixel-wise dynamic depthwise conv is applied in the authors' code by a CuPy kernel (basicsr/archs/kpn_pixel.py);
  here it is plain PyTorch (dbis.dstnetplus.blocks.dynconv.dynamic_dwconv, the same kernel as DSTNet+).
This package is a re-implementation in plain PyTorch.

What differs from the authors' code, none of it changing the computation on the benchmark's frame sizes: the dynamic
conv as nine float64 multiply-adds in the CuPy kernel's order; the fixed Haar weights rebuilt in code; the two
propagation directions one class with a flag; reflect padding to a multiple of 16 for other frame sizes (the authors'
code fails there). The benchmark runs the authors' code in float32 on non-overlapping clips of 30 frames (25 for the
DVD weights); restore() does the same by default.

Layout: net.py (DSTNet, fold), encoder.py (DSTNetEncoder: first conv, two Haar splits, the high-frequency branches),
blocks/ (dynconv.py: the two dynamic convs, transformer.py: CWGDN, propagation.py: the recurrent propagation; the Haar
wavelet and residual blocks are shared with dbis/dstnetplus).
"""
from .encoder import DSTNetEncoder
from .net import DSTNet, fold

ENCODER = "DSTNetEncoder"
ENCODER_PREFIX = ""
__all__ = ["DSTNet", "DSTNetEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
