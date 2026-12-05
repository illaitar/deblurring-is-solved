"""BasicVSR++ for video deblurring (Chan, Zhou, Xu and Loy, "BasicVSR++: Improving Video Super-Resolution with Enhanced
Propagation and Alignment", CVPR 2022; deblurring in "On the Generalization of BasicVSR++ to Video Deblurring and
Denoising", arXiv 2204.05308): dbis-BasicVSRPlusPlus (GoPro weights), dbis-BasicVSRPlusPlus-DVD (DVD weights) and
dbis-SelfHVD-HVD (SelfHVD's weights, see below).

Credits and licenses
  BasicVSR++  https://github.com/ckkelvinchan/BasicVSR_PlusPlus (commit bbd417c), by Kelvin C.K. Chan, Shangchen Zhou,
              Xiangyu Xu, Chen Change Loy; Apache License 2.0 ("Copyright (c) MMEditing Authors. All rights reserved.",
              LICENSE of the repository). Architecture and weights (basicvsr_plusplus_deblur_{gopro,dvd}) are theirs.
  SPyNet      Ranjan and Black, CVPR 2017 (the mmedit implementation; its weights are inside the checkpoints).
  SelfHVD     dbis-SelfHVD-HVD: Xu et al., "Self-Supervised Real-World Handheld Video Deblurring", CVPR 2026 (arXiv
              2508.08605), https://github.com/cshonglei/SelfHVD (commit b4928ef), an mmediting 0.14 fork, Apache License
              2.0 ("Copyright (c) MMEditing Authors", LICENSE of the repository). Its released pretrain.pth is the same
              BasicVSR++ generator (mid_channels 64, 15 blocks, is_low_res_input False; the arch files are byte-identical
              to BasicVSR_PlusPlus) trained self-supervised on HVD real handheld videos (no ground truth; label HVD).
              Benchmark preset: the whole sequence as one clip, float32 (precision="fp32" in its registry args), no
              test-time fine-tuning.
This package is a re-implementation in plain PyTorch; mmcv's modulated deformable conv is torchvision.ops.deform_conv2d
with the mask (as in the benchmark adapter eval/adapters/basicvsrpp.py). The authors' cpu_cache (features moved to the
CPU for clips over 100 frames) is not kept: everything stays on the GPU, the same computation.

dbisf-BasicVSRPlusPlus (GoPro weights, BasicVSRPlusPlus(fast=True)) is the same network run faster: fast.py (compiled
recurrent steps, the benchmark's sliding window with per-frame caching, CUDA graphs) and blocks/deform_triton.py (the
deformable im2col and the flow warp as Triton kernels, written for dbisf).

Layout: net.py (BasicVSRPlusPlus, fold), encoder.py (BasicVSRPlusPlusEncoder: feat_extract, 1/4 features), fast.py
(fast=True: FastMixin, WindowStepper), blocks/ (spynet.py, alignment.py, residual.py, flow_warp.py, deform_triton.py).
"""
from .encoder import BasicVSRPlusPlusEncoder
from .net import BasicVSRPlusPlus, fold

ENCODER = "BasicVSRPlusPlusEncoder"
ENCODER_PREFIX = ""
__all__ = ["BasicVSRPlusPlus", "BasicVSRPlusPlusEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
