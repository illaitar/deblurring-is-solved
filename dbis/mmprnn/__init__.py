"""MMP-RNN (Wang, Lu, Zhang, Wang, Li, Okutomi, Xu, Lu, "Efficient Video Deblurring Guided by Motion Magnitude",
ECCV 2022) for inference: dbis-MMP-RNN-GoPro (the authors' GoPro model), dbis-MMP-RNN-BSD2 (the authors' BSD model,
fed BGR as it was trained), dbis-MMP-RNN-REDSours (our retraining on REDS with the authors' code and recipe), and
dbisf-MMP-RNN-GoPro (the fast version of the GoPro model).

Credits and licenses
  MMP-RNN   https://github.com/sollynoay/MMP-RNN (commit 85f9906), MIT License, Copyright (c) 2022 Yusheng Wang.
            Architecture (MMP-RNN/model/MMPRNN.py, UNet.py, arches.py) and the GoPro and BSD weights are theirs; the
            MMP-Net prior (UNet) weights are part of every checkpoint (cell.prior.*).
This package is a re-implementation in plain PyTorch (no thop, cv2 or the authors' repository).

What differs from the authors' code, none of it changing the computation: the torch.load of ./model_best.pth.tar in
RDBCell.__init__ is gone (the prior's weights come with the checkpoint); the unused options (GSA fusion, attention in
the RDBs) are dropped; the input normalisation (x - 127.5) / 255 is written x - 0.5 on [0, 1] input; h and w are
replicate-padded to a multiple of 4 (the authors' code needs it and has no padding; GoPro, BSD, REDS need none).
The benchmark (eval/adapters/rnnfam.py) runs each sequence in one pass, state from zero at its first frame, fp32;
restore() does the same, and fills the four edge frames the benchmark leaves out (see MMPRNN).

dbisf (MMPRNN(fast=True, precision="fp16", channels_last=True, pad8=True), weights qc64), the same function in another
order (blocks/fast.py; float32 outputs within 2e-6 of dbis):
  * every feature map zero-padded to multiples of 8 channels per piece (18 -> 24, 27 -> 32, 36 -> 40, 90 -> 96, the
    cell input 36 + 36 + 18 -> 40 + 40 + 24), the weights scattered into the padded layout: cuDNN's aligned float16
    NHWC kernels instead of its padding kernels and unaligned implicit GEMMs;
  * the residual dense blocks without their growing concatenations (FastRDB), MMP-Net's BatchNorms folded;
  * the frame read as 8 channels by its three convs (F_B0, MMP-Net's 9x9, the skip conv), the skip conv made when the
    frame enters; CAT's channel attention folded into the fusion conv's weights per window (from the kept spatial
    means of the cell outputs, in float32);
  * a float16 copy of the weights (no casts in a step), channels_last; each streamed frame one function (cell of frame
    t+2 + head of frame t) for torch.compile.

Layout (the same for every method of dbis):
  net.py        MMPRNN (restore(), step(), forward = the authors' Model.forward on a clip) and fold()
  encoder.py    MMPRNNEncoder: the per-frame front of the RNN cell (prior, F_B0 + MMAM, F_B1, F_B2)
  blocks/       common.py (convs, dense layers, RDB, RDNet, channel attention), prior.py (MMP-Net U-Net),
                cell.py (MMAM, the cell, CAT fusion, reconstructor), fast.py (dbisf: padded layouts, FastRDB,
                FastMMPRNN)
"""
from .encoder import MMPRNNEncoder
from .net import MMPRNN, fold

ENCODER = "MMPRNNEncoder"
ENCODER_PREFIX = ""
__all__ = ["MMPRNN", "MMPRNNEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
