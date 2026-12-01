"""FGST (Lin, Cai, Hu, Wang, Yan, Zou, Ding, Zhang, Timofte, Van Gool, "Flow-Guided Sparse Transformer for Video
Deblurring", ICML 2022) for inference: dbis-FGST (GoPro weights) and dbis-FGST-DVD (DVD weights).

Credits and licenses
  FGST / VR-Baseline  https://github.com/linjing7/VR-Baseline (commit df795c3611ebfc99079c0ba43ad4524daa7fa8c8), by Jing
                      Lin et al., built on MMEditing. License: Apache License 2.0 ("Copyright (c) MMEditing Authors. All
                      rights reserved." in LICENSE). Architecture and the released weights (FGST_gopro.pth,
                      FGST_dvd.pth) are theirs.
  SPyNet              (Ranjan and Black, CVPR 2017) as implemented in MMEditing (basicvsr_net.py), Apache 2.0.
This package is a re-implementation in plain PyTorch (no mmcv/mmedit/einops). einops rearrange + einsum of the window
attention are written as reshape/permute + matmul; the CPU feature cache of the authors (T > 30) is dropped (it only
moves tensors), except that the embedding then runs frame by frame as the authors' code does.

Preset (eval/adapters/fgst.py, the leaderboard rows): the whole video in one forward pass (window=None), whole
frames, replicate padding to a multiple of 12 (restore(); forward() alone pads with reflect as the authors), fp32.

Layout: net.py (FGST, fold), encoder.py (FGSTEncoder: SPyNet, embedding, encoder_1/2 and patch merging),
blocks/ common.py (residual blocks, flow_warp), spynet.py, attention.py (FGSW_MSA, FGAB, FGABs).
"""
from .encoder import FGSTEncoder
from .net import FGST, fold

ENCODER = "FGSTEncoder"
ENCODER_PREFIX = ""
__all__ = ["FGST", "FGSTEncoder", "fold", "ENCODER", "ENCODER_PREFIX"]
