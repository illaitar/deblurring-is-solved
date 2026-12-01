"""STDAN (Zhang, Xie, Yao, "Spatio-Temporal Deformable Attention Network for Video Deblurring", ECCV 2022) for
inference: dbis-STDAN (STDAN-Stack, GoPro weights) and its released BSD (1/2/3) and DVD checkpoints.

Credits and licenses
  STDAN       https://github.com/huicongzhang/STDAN (commit f826116), MIT License, Copyright (c) 2022 huicong zhang.
              Architecture (models/STDAN_Stack.py, models/model/STDAN.py, models/submodules.py), the test procedure
              (core/test.py) and the weights (GOPRO_release.pth, DVD_release.pth, BSD*ms*ms_release.pth) are theirs.
  Deformable DETR (multi-scale deformable attention, models/ops of STDAN), Copyright (c) 2020 SenseTime, Apache
              License 2.0: the sampling here is its PyTorch reference ms_deform_attn_core_pytorch (blocks/msda.py).
This package is a re-implementation in plain PyTorch (no einops, no CUDA extension, no mmflow).

What differs from the authors' code, none of it changing the maths: the CUDA MultiScaleDeformableAttention op is the
grid_sample formulation (float32, as the op), reference points are built without the all-ones valid ratios, and the
modules of STDAN_Stack.recons_net sit at the top level (fold() drops the prefix).

STDANet++ (Zhang, Xie, Zhang, Yao, "Patch-Based Spatio-Temporal Deformable Attention BiRNN for Video Deblurring",
TCSVT 2025): dbis-STDANetPP (whole frames) and dbis-STDANetPPtiled (the authors' 256 px patch test), GoPro / BSD2 / DVD.
  STDANet++   https://github.com/huicongzhang/STDANetPP (commit 3b9574a), MIT License, Copyright (c) 2023 huicong zhang.
              blocks/stdanetpp.py, swin.py (from RVRT, as included there), spynet.py, pp_util.py are the authors' files
              (basicsr/archs) with only the imports changed: einops -> blocks/rearrange.py (pure permutes), the CUDA
              op -> blocks/msda.py, the registry removed, checkpoint() calls direct, alignment always built.
              net.STDANetPP adds the test procedure (test_by_clip / test_by_patch) and the benchmark's exact
              memory-lean reconstruction head.

Layout:
  net.py        STDAN (5-frame STDAN-Stack, restore()), STDANetPP (clips, restore()), fold() (both checkpoints)
  encoder.py    STDANEncoder: per-frame input block and two stride-2 stages (1, 1/2, 1/4); STDANetPPEncoder
  blocks/       common.py (ResBlock, warps), msda.py (deformable attention sampling), attention.py (MMA, MSA),
                STDANet++: stdanetpp.py, swin.py, spynet.py, pp_util.py, rearrange.py
"""
from .encoder import STDANEncoder, STDANetPPEncoder
from .net import STDAN, STDANetPP, fold

ENCODER = "STDANEncoder"
ENCODER_PREFIX = ""
__all__ = ["STDAN", "STDANetPP", "STDANEncoder", "STDANetPPEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
