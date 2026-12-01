"""DBN (Su, Delbracio, Wang, Sapiro, Heidrich and Wang, "Deep Video Deblurring for Hand-held Cameras", CVPR 2017) for
inference: dbis-DBN-DVD.

Credits and licenses
  DBN         paper and the original Lasagne/Theano code https://github.com/shuochsu/DeepVideoDeblurring (commit c23eeac),
              whose LICENSE file is kept with it in ext/DBN. That code is not used here.
  SimDeblur   https://github.com/ljzycmd/SimDeblur (commit 0a6da06), MIT License, Copyright (c) 2021 Mingdeng Cao: the
              PyTorch re-implementation (simdeblur/model/backbone/dbn/dbn.py) this package follows and the DVD-trained
              checkpoint (dbn_ckpt.pth, SimDeblur docs/checkpoints.md) the benchmark uses. No GoPro checkpoint exists.
This package is a re-implementation in plain PyTorch with the same module names (F0, D1, F1_1, ..., F6_2; each an
nn.Sequential of a convolution and BatchNorm2d with eps 1e-3, kept unfolded).

DBN.forward(x (b, 5, 3, h, w)) -> (b, 3, h, w): the 5 frames stacked on the channels (early fusion), a U-Net with three
stride-2 stages and additive skips, the output added to the centre frame. restore(frames): the authors' test window
[t-2..t+2] -> t, stride 1, one network call per output (eval/adapters/nb_dbn.py); fp32, whole frames, pad to 8.
The first and last two frames of a clip (not scored by the benchmark) use windows with the end frames repeated.

Layout: net.py (DBN, fold), encoder.py (DBNEncoder: F0 .. F3_3), blocks/conv_bn.py (conv + BatchNorm).
"""
from .encoder import DBNEncoder
from .net import DBN, fold

ENCODER = "DBNEncoder"           # dbis.load_encoder: the encoder class and the prefix of its weights in the state dict
ENCODER_PREFIX = ""
__all__ = ["DBN", "DBNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
