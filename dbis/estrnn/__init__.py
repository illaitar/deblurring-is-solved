"""ESTRNN (Zhong, Gao, Zheng, Wang, "Efficient Spatio-Temporal Recurrent Neural Network for Video Deblurring",
ECCV 2020; extended as "Real-world Video Deblurring: A Benchmark Dataset and An Efficient Recurrent Neural Network",
IJCV 2023) for inference: dbis-ESTRNN-GoPro, dbis-ESTRNN-BSD2, dbis-ESTRNN-REDS-ours (one architecture, C80B15), and
dbisf-ESTRNN-GoPro (the fast version of the GoPro model).

Credits and licenses
  ESTRNN      https://github.com/zzh-tech/ESTRNN (commit c7e7a49), MIT License, Copyright (c) 2020 Zhihang Zhong.
              Architecture (model/ESTRNN.py) and the BSD 2ms16ms weights (ESTRNN_C80B15_BSD_2ms16ms.tar) are theirs.
              The GoPro and REDS checkpoints were trained by the benchmark (MSU) with the authors' code and recipe.
This package is a re-implementation in plain PyTorch (no thop, no import of the authors' code).

What differs from the authors' code, none of it changing the computation:
  * the RNN cell is flattened into the network (F_B0 .. F_h at the top level, fold() drops "model.cell.");
  * GSA pools with flatten(1) instead of squeeze() (the same for every batch size);
  * the input conversion (BGR, minus 0.5) and its inverse are inside the network; frames in [0, 1] RGB;
  * restore() streams the clip frame by frame in one pass from a zero state (as eval/adapters/rnnfam.py, which equals
    the authors' Model.forward on the whole sequence); H and W are replicate-padded to a multiple of 4 if needed.

dbisf (ESTRNN(fast=True, precision="fp16", channels_last=True, fast_rdb=True)), the same function in another order:
  * GSA + Reconstructor folded into one transposed conv whose weights are made per window from GSA's channel
    weights (blocks/fasthead.py): 6.6 instead of 44 GMAC per 720p frame;
  * the residual dense blocks without their growing concatenations (blocks/rdb.py FastRDB);
  * a float16 copy of the cell's weights (no casts in a step), channels_last, the input as 8 channels with the BGR
    order in the first conv; each streamed frame one function (cell + head) for torch.compile.

Layout: net.py (ESTRNN, fold), encoder.py (ESTRNNEncoder: F_B0, F_B1, F_B2), blocks/rdb.py, blocks/fusion.py,
blocks/fasthead.py.
"""
from .encoder import ESTRNNEncoder
from .net import ESTRNN, fold

ENCODER = "ESTRNNEncoder"
ENCODER_PREFIX = ""
__all__ = ["ESTRNN", "ESTRNNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
