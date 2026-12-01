"""MemDeblur (Bo Ji and Angela Yao, "Multi-Scale Memory-Based Video Deblurring", CVPR 2022) for inference and
training: dbis-MemDeblur, the GoPro (original 1280x720) model of config/memdeblur_gopro_ori.yml.

Credits and licenses
  MemDeblur   https://github.com/jibo27/MemDeblur (commit a280f02), by Bo Ji and Angela Yao. MIT License,
              Copyright (c) 2020 Zhihang Zhong (the LICENSE file of the repository, inherited from ESTRNN).
              Architecture, test protocol and weights (memdeblur_gopro_ori.pth.tar) are theirs.
  STCN        https://github.com/hkchengrex/STCN (Cheng et al., NeurIPS 2021, MIT License): the memory bank with top-k
              read-out and the ResNet-50 stem of the key/value encoders (mod_resnet.py), as vendored by MemDeblur.
  mmediting   https://github.com/open-mmlab/mmediting (Apache 2.0): the residual blocks (modules.py).
This package is a re-implementation in plain PyTorch; it imports nothing from these repositories.

MemDeblur.forward(x (B, T, 3, H, W) RGB in [0, 1]) runs the whole clip as the authors' test.py does (test_frames = -1):
a backward recurrent pass over all frames with a feature memory, then forward passes at scales 1/4, 1/2, 1 with a
memory of the 5 most recent entries (test_mem_length 5) and top-20 read-out; the full-scale output is returned. The
benchmark adapter (eval/adapters/memdeblur.py) feeds the frames as BGR (the authors' lmdb data come from cv2.imread),
centred (x - 0.5), H and W replicate-padded to multiples of 4; dbis does the same inside forward. Defaults of
restore(): the whole clip as one window, fp16 autocast (the precision of the leaderboard run).

What differs from the authors' code: the memory banks are local objects of each forward call instead of attributes
cleared at its start; the unused conv_hr / conv_last and the ImageNet ResNet-50 download are dropped (every tensor
comes from the checkpoint). No change to the computation.

dbisf-MemDeblur (MemDeblur(fast=True), blocks/fast.py, blocks/topk.py): the same network and weights (rounded, store in
registry.json). A float16 channels_last copy of the modules with the BatchNorms of the key / value encoders folded into
their convolutions; the memory read-out without the dense [queries x entries] affinity: the top 20 of the authors'
float32 affinity found by a Triton kernel (chunk maxima, then the 20 best chunks; the same entries as torch.topk), the
softmax over them, and the weighted sum of the 20 selected values (embedding_bag) instead of a product with an affinity
matrix that is zero elsewhere; the per-frame blocks compiled one by one (restore(compile=...)). For the benchmark's
stream (a 100-frame window per output frame, the oldest frame emitted) fast_first() runs only what that frame depends
on: the backward pass over the window and the forward pass of frame 0, which reads no forward memory (factory of
diag/dbis_port/work/memdeblur: per-frame encodings kept in a ring, the whole step one CUDA graph).
"""
from .encoder import MemDeblurEncoder
from .net import MemDeblur, fold

ENCODER = "MemDeblurEncoder"
ENCODER_PREFIX = ""
__all__ = ["MemDeblur", "MemDeblurEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
