"""RNN-MBP (Zhu, Dong, Pan, Wu, Wang, "Deep Recurrent Neural Network with Multi-scale Bi-directional Propagation for
Video Deblurring", AAAI 2022) for inference: dbis-RNN-MBP, the GoPro model.

Credits and licenses
  RNN-MBP     https://github.com/XJTU-CVLAB-LOWLEVEL/RNN-MBP (commit d0f1202). The repository states NO LICENSE (no
              LICENSE file, none in the README): all rights remain with the authors; use for research only and ask the
              authors for anything else. Architecture (model/RNN-MBP.py, model/arches.py, built on MPRNet's CAB / ORB
              and on the ESTRNN code), test protocol (test.py, train/test.py) and the GoPro weights
              (model_best(GOPRO).pth.tar) are theirs.
This package is a re-implementation in plain PyTorch (no thop, no repository imports).

RNNMBP.forward is the authors' Model.forward (n_features 96, past/future frames 2); the unused `fusion` conv is kept so
the checkpoint loads strictly. Their input convention (BGR frames, x - 0.5, output + 0.5) is applied inside, so the
network takes and returns RGB in [0, 1]. restore() follows their 20-frame test chunks (overlap 4, last chunk
end-aligned, first computation kept); the first two and last two frames of a clip get no output from the authors and
are returned as the input. The benchmark feeds GoPro's blur_gamma frames (the ESTRNN lmdb recipe) in fp16.

dbisf-RNN-MBP (RNNMBP(fast=True, window=12), weights qc32): the same network in float16 (blocks/fast.py: 1x1 convs
moved below the bilinear resampling, TFR's 1x1 chains multiplied out, the state-free first encoder level once per
frame, only the recursion steps the kept frames need), 12-frame chunks instead of 20, the four parts compiled.

Layout (the same for every method of dbis):
  net.py        the full network: RNNMBP (restore()), chunks(), fold() (the authors' checkpoint -> the state dict)
  encoder.py    RNNMBPEncoder: the per-frame shallow cell, loaded alone by dbis.load_encoder()
  blocks/       common.py (convs, resampling), attention.py (CALayer, CAB, CABs), mbp.py (recurrent encoder and
                decoder cells, TFR), fast.py (the float16 folded parts of dbisf)
"""
from .encoder import RNNMBPEncoder
from .net import RNNMBP, chunks, fold

ENCODER = "RNNMBPEncoder"
ENCODER_PREFIX = ""
__all__ = ["RNNMBP", "RNNMBPEncoder", "chunks", "fold", "ENCODER", "ENCODER_PREFIX"]
